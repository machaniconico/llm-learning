"""Compare one Studio export with its source on CPU."""

import json
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path
from time import perf_counter

import torch
from tokenizers import Tokenizer

from .config import RUNS, ExportBenchmarkConfig, GenerateConfig
from .export import (
    DTYPES,
    TOKEN_IDS,
    Manifest,
    _mapped,
    _safe,
    hf_configs,
    load_int8_checkpoint,
    read_export,
)
from .generate import generate_ids, prompt_ids
from .model import Transformer
from .paths import confined
from .tokenizer import fingerprint, load_tokenizer
from .train_hf import hf_modules
from .train_pretrain import checkpoint, file_id, load_model


def _validate_weights(m: Manifest, model: Transformer) -> None:
    params = list(model.parameters())
    if any(not p.isfinite().all() for p in params):
        raise ValueError("nonfinite checkpoint weight")
    if sum(p.nbytes for p in params) != m.source_weight_bytes:
        raise ValueError("invalid source weight size")
    if m.format == "checkpoint":
        size = sum(
            p.nbytes if p.ndim == 1 else p.numel() + 4 * p.size(0) for p in params
        )
    else:
        from safetensors import safe_open

        path = Path(m.path)
        weights = model.state_dict()
        for name, config in hf_configs(m.model, weights, m.precision).items():
            if json.loads((path / name).read_bytes()) != config:
                raise ValueError(f"invalid HF {name}")
        size = 0
        with safe_open(path / "model.safetensors", framework="pt") as file:
            expected = {
                name: x.shape for name, x, _ in _mapped(m.model, weights, False)
            }
            if set(file.keys()) != expected.keys():
                raise ValueError("invalid HF weight keys")
            for name, shape in expected.items():
                tensor = file.get_tensor(name)
                if (
                    tensor.shape != shape
                    or tensor.dtype != DTYPES[m.precision]
                    or not tensor.isfinite().all()
                ):
                    raise ValueError("invalid HF weight")
                size += tensor.nbytes
    if size != m.export_weight_bytes:
        raise ValueError("invalid export weight size")


def _measure(
    load: Callable,
    tok: Tokenizer,
    ids: list[int],
    limit: int,
    *,
    validate: Callable | None = None,
    hf: bool = False,
) -> dict:
    start = perf_counter()
    model = load()
    load_ms = (perf_counter() - start) * 1000
    if validate:
        validate(model)
    cfg = GenerateConfig(max_tokens=limit)
    start = perf_counter()
    if hf:
        inputs = torch.tensor([ids])
        output = model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=limit,
            do_sample=False,
            **TOKEN_IDS,
        )
        tokens = output[0, len(ids) :].tolist()
    else:
        tokens = [t for t, _ in generate_ids(model, ids, cfg, greedy=True)]
    elapsed = (perf_counter() - start) * 1000
    return {
        "load_ms": load_ms,
        "generate_ms": elapsed,
        "tokens_per_second": len(tokens) * 1000 / elapsed if elapsed else None,
        "generated_tokens": len(tokens),
        "token_ids": tokens,
        "text": tok.decode(tokens, skip_special_tokens=True),
    }


def _compare(a: list[int], b: list[int], m: Manifest) -> dict:
    matches = [x == y for x, y in zip_longest(a, b)]
    return {
        "exact_match": a == b,
        "token_match_rate": sum(matches) / len(matches) if matches else 1.0,
        "first_diff_index": None if a == b else matches.index(False),
        "size_ratio": m.export_weight_bytes / m.source_weight_bytes,
        "cosine_similarity": m.cosine_similarity,
    }


def benchmark_export(
    cfg: ExportBenchmarkConfig, *, require_hf: Callable[[], tuple] = hf_modules
) -> dict:
    m = read_export(cfg.export_name, strict_files=True)
    if m.format == "gguf":
        raise ValueError("GGUF inference requires llama.cpp")
    if m.format == "hf":
        transformers, _, _ = require_hf()
    path = Path(m.path)
    source = confined(_safe(checkpoint(m.run_id, m.which)), RUNS)
    if not source.exists():
        raise FileNotFoundError(source)
    if not source.is_file():
        raise ValueError("invalid checkpoint path")
    try:
        if m.source_sha256 is not None and file_id(source) != m.source_sha256:
            raise ValueError("checkpoint SHA-256 mismatch, re-export the model")
        tok = load_tokenizer(path / "tokenizer.json")
        if fingerprint(tok) != m.tokenizer:
            raise ValueError("export tokenizer mismatch")
        ids = prompt_ids(tok, cfg.prompt, cfg.chat)
        if len(ids) + cfg.max_tokens > m.model.context_len:
            raise ValueError("prompt + max_tokens exceeds context_len")

        def original():
            return load_model(source, tok, "cpu", m.model, expected_step=m.step)

        def exported():
            if m.format == "hf":
                return transformers.AutoModelForCausalLM.from_pretrained(
                    path,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype="auto",
                ).eval()
            model = load_int8_checkpoint(path / "model.int8.pt", tok, "cpu")
            if model.config != m.model:
                raise ValueError("INT8 model mismatch")
            return model

        fp32 = _measure(
            original,
            tok,
            ids,
            cfg.max_tokens,
            validate=lambda model: _validate_weights(m, model),
        )
        result = _measure(exported, tok, ids, cfg.max_tokens, hf=m.format == "hf")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"benchmark failed: {exc}") from exc
    return {
        "export_name": m.export_name,
        "format": m.format,
        "precision": m.precision,
        "source": {"run_id": m.run_id, "which": m.which, "step": m.step},
        "device": "cpu",
        "max_tokens": cfg.max_tokens,
        "chat": cfg.chat,
        "fp32": fp32,
        "exported": result,
        "comparison": _compare(fp32["token_ids"], result["token_ids"], m),
    }
