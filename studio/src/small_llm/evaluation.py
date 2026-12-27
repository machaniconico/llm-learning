"""Deterministic, single-model scoring shared by the CLI and Inspector."""

import json
import math
from hashlib import sha256
from itertools import islice
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .config import DATA, RUNS, EvalConfig, EvalExport, GenerateConfig
from .data import dpo_pairs, grpo_problems, json_lines, read_split
from .export import (
    _safe,
    _snapshot,
    export_tokenizer,
    load_export_model,
    read_export,
    validate_export_weights,
)
from .generate import generate_ids
from .model import Transformer, device_name
from .paths import confined
from .tokenizer import TOKENIZER, fingerprint
from .train_dpo import token_logps
from .train_grpo import reward
from .train_pretrain import batch_loss, checkpoint, file_id, load_model

GENERATION = GenerateConfig(max_tokens=16)


def _checked(path: Path, root: Path = DATA) -> Path:
    confined(_safe(path), root)
    return path


def _load(cfg: EvalConfig, device: str) -> tuple[Transformer, Tokenizer, dict]:
    if isinstance(cfg, EvalExport):
        m = read_export(cfg.export_name, strict_files=True)
        if m.format != "checkpoint":
            raise ValueError(
                "Studio チェックポイントまたは Studio INT8 を選択してください。"
            )
        tok = export_tokenizer(m)
        validate_export_weights(m)
        model = load_export_model(m, tok, device, None)
        info = m.model_dump(
            include={"run_id", "which", "step", "export_name", "format", "precision"}
        )
        return model, tok, {"kind": "export", **info}

    path = _checked(checkpoint(cfg.run_id, cfg.which), RUNS)
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_file():
        raise ValueError("invalid checkpoint file")
    if not _checked(TOKENIZER).is_file():
        raise ValueError("missing checkpoint tokenizer")
    # Validate full weights (including tied embeddings) before loading onto the device.
    config, tok, step, weights = _snapshot(path)
    del weights
    model = load_model(path, tok, device, config, expected_step=step)
    return (
        model,
        tok,
        {"kind": "checkpoint", "run_id": cfg.run_id, "which": cfg.which, "step": step},
    )


def _skip(code: str, message: str) -> dict:
    return {"status": "skipped", "reason": {"code": code, "message": message}}


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise FloatingPointError
    return value


def _perplexity(model, tok, device, limit, info):
    length = min(512, model.config.context_len)
    path = _checked(DATA / "val.bin")
    meta_path = _checked(path.with_suffix(".json"))
    info.update(file=str(path), window=length)
    if not path.is_file() or not meta_path.is_file():
        return _skip("missing", "val.bin または val.json がありません。")
    identity = fingerprint(tok)
    try:
        meta = json.loads(meta_path.read_bytes())
        if (
            type(meta["count"]) is not int
            or meta["count"] < 0
            or meta["dtype"] not in ("uint16", "uint32")
            or not isinstance(meta["tokenizer"], str)
        ):
            raise ValueError
        if meta["tokenizer"] != identity:
            return _skip(
                "tokenizer_mismatch", "検証データの tokenizer が一致しません。"
            )
        if meta["count"] <= length:
            size = 2 if meta["dtype"] == "uint16" else 4
            if path.stat().st_size != meta["count"] * size:
                raise ValueError
            return _skip("too_short", f"検証には {length + 1} トークン以上必要です。")
        ids = read_split(path, length, identity)
    except (KeyError, TypeError, ValueError, RecursionError):
        return _skip("corrupt", "検証データの形式またはサイズが不正です。")

    batches = min(limit, (len(ids) - 1) // length)
    tokens = batches * length
    sample = ids[: tokens + 1].copy()
    info.update(batches=batches, tokens=tokens, sha256=sha256(sample).hexdigest())
    if sample.max() >= model.config.vocab_size:
        return _skip("invalid_token", "語彙範囲外のトークンがあります。")
    windows = torch.tensor(sample, dtype=torch.long).unfold(0, length + 1, length)
    losses = []
    for row in windows:
        batch = (row[None, :-1], row[None, 1:])
        losses.append(_finite(batch_loss(model, batch, device).item()))
    # Every complete window contributes exactly length targets.
    loss = math.fsum(losses) / batches
    return {
        "status": "ok",
        "val_loss": loss,
        "perplexity": math.exp(min(loss, 80)),
        "capped": loss > 80,
    }


def _dpo(model, pairs, device):
    margins = []
    for pair in pairs:
        x, y = (torch.stack(t).to(device) for t in zip(*pair))
        chosen, rejected = token_logps(model, x, y).double().sum(dim=1).tolist()
        margins.append(_finite(chosen - rejected))
    wins = sum(m > 0 for m in margins)
    total = len(pairs)
    return {
        "status": "ok",
        "wins": wins,
        "total": total,
        "win_rate": wins / total,
        "mean_margin": math.fsum(margins) / total,
    }


def _grpo(model, tok, problems, prompts):
    examples = []
    correct = 0
    for index, (ids, answer) in enumerate(problems):
        stream = generate_ids(model, ids, GENERATION, greedy=True, check_finite=True)
        generated = tok.decode([token for token, _ in stream])
        hit = bool(reward(generated, answer))
        correct += hit
        if len(examples) < 5:
            examples.append(
                {
                    "prompt": prompts[index],
                    "expected": answer,
                    "generated": generated,
                    "correct": hit,
                }
            )
    return {
        "status": "ok",
        "accuracy": correct / len(problems),
        "correct": correct,
        "total": len(problems),
        "examples": examples,
    }


def _posttrain(name, model, tok, device, info):
    path = _checked(DATA / f"{name}-kit.jsonl")
    if not path.exists():
        path = _checked(DATA / f"{name}-demo.jsonl")
    if not path.exists():
        return _skip("missing", f"{name} のキットまたはデモを作成してください。")
    info.update(file=str(path))
    if not path.is_file():
        return _skip("invalid", "JSONL ファイルが不正です。")
    info.update(sha256=file_id(path))
    length = model.config.context_len
    try:
        if name == "dpo":
            rows = dpo_pairs(path, tok, length)
        else:
            rows = grpo_problems(path, tok, length, GENERATION.max_tokens)
            # Preserve the original text even when tokenizer normalization is lossy.
            prompts = [row["prompt"] for _, row in islice(json_lines(path), 5)]
    except ValueError as exc:
        return _skip("invalid", str(exc))
    if not rows:
        return _skip("empty", "評価データが空です。")
    if name == "dpo":
        return _dpo(model, rows, device)
    return _grpo(model, tok, rows, prompts)


@torch.inference_mode()
def evaluate_model(cfg: EvalConfig) -> dict:
    device = device_name()
    model, tok, info = _load(cfg, device)
    model.eval()
    info.update(tokenizer=fingerprint(tok), context_len=model.config.context_len)
    metrics = {}
    for name in ("perplexity", "dpo", "grpo"):
        conditions = {}
        if name == "grpo":
            conditions.update(greedy=True, max_tokens=GENERATION.max_tokens)
        try:
            if name == "perplexity":
                result = _perplexity(model, tok, device, cfg.val_batches, conditions)
            else:
                result = _posttrain(name, model, tok, device, conditions)
        except FloatingPointError:
            result = _skip("non_finite", "計算結果に非有限値が含まれています。")
        metrics[name] = conditions | result
    return {
        "model": info,
        "device": device,
        "val_batches": cfg.val_batches,
        "metrics": metrics,
    }
