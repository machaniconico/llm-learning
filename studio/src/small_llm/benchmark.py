"""Compare one Studio export with its source on CPU."""

from collections.abc import Callable
from itertools import zip_longest
from time import perf_counter

import torch
from tokenizers import Tokenizer

from .config import RUNS, ExportBenchmarkConfig, GenerateConfig
from .export import (
    TOKEN_IDS,
    Manifest,
    _safe,
    export_tokenizer,
    load_export_model,
    read_export,
    validate_export_weights,
)
from .generate import generate_ids, prompt_ids
from .model import Transformer
from .paths import confined
from .train_hf import hf_modules
from .train_pretrain import checkpoint, file_id, load_model


def _validate_weights(model: Transformer) -> None:
    params = list(model.parameters())
    if any(not p.isfinite().all() for p in params):
        raise ValueError("nonfinite checkpoint weight")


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
    else:
        transformers = None
    source = confined(_safe(checkpoint(m.run_id, m.which)), RUNS)
    if not source.exists():
        raise FileNotFoundError(source)
    if not source.is_file():
        raise ValueError("invalid checkpoint path")
    try:
        if m.source_sha256 is not None and file_id(source) != m.source_sha256:
            raise ValueError("checkpoint SHA-256 mismatch, re-export the model")
        tok = export_tokenizer(m)
        ids = prompt_ids(tok, cfg.prompt, cfg.chat)
        if len(ids) + cfg.max_tokens > m.model.context_len:
            raise ValueError("prompt + max_tokens exceeds context_len")

        def original():
            return load_model(source, tok, "cpu", m.model, expected_step=m.step)

        validate_export_weights(m)

        def exported():
            return load_export_model(m, tok, "cpu", transformers)

        fp32 = _measure(
            original,
            tok,
            ids,
            cfg.max_tokens,
            validate=_validate_weights,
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
