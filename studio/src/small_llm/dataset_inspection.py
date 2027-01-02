"""Bounded CPU inspection of validated, normalized uploads."""

import re
import unicodedata
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from .config import PRESETS, GRPOConfig
from .data import checked_text, document_ids, dpo_fits, grpo_fits, json_lines
from .generate import prompt_ids
from .tokenizer import load_tokenizer
from .train_sft import chat_tokens

ROW_BYTES = 128 * 1024
TOTAL_BYTES = 1024**2
ROW_CALLS = 256
TOTAL_CALLS = 20_000


class _TokenizationError(Exception):
    pass


def _call_tokenizer(operation, *args, **kwargs):
    """Translate tokenizer failures without swallowing errors in aggregation."""
    try:
        return operation(*args, **kwargs)
    except Exception as exc:
        raise _TokenizationError from exc


def _cost(kind, row):
    if kind == "sft":
        messages = row["messages"]
        return len(messages), sum(len(m["content"].encode()) for m in messages)
    keys = {
        "pretrain": ("text",),
        "dpo": ("prompt", "chosen", "prompt", "rejected"),
        "grpo": ("prompt", "answer"),
    }[kind]
    return len(keys), sum(len(row[key].encode()) for key in keys)


def _mask(tok, ids, targets, length):
    first = next(i for i, label in enumerate(targets) if label != -100)
    positions = set()
    for start in (0, max(0, length - 32), length, first):
        positions.update(range(start, min(start + 32, len(targets))))
    spans = []
    for i in sorted(positions):
        state = "masked" if targets[i] == -100 else "supervised"
        if i >= length:
            state = "truncated"
        if not spans or spans[-1]["end"] != i or spans[-1]["state"] != state:
            spans.append({"start": i, "end": i, "state": state, "pieces": []})
        spans[-1]["pieces"].append(_call_tokenizer(tok.id_to_token, ids[i + 1]) or "�")
        spans[-1]["end"] = i + 1
    return spans


def _answer_format(answer):
    # Match train_grpo.reward before classifying the expected answer.
    normalized = unicodedata.normalize("NFKC", answer).strip()
    if len(normalized.splitlines()) > 1:
        kind = "multi_line"
    elif re.fullmatch(r"[+-]?[0-9]+", normalized):
        kind = "integer"
    elif re.fullmatch(r"[+-]?[0-9]+\.[0-9]+", normalized):
        kind = "decimal"
    else:
        kind = "single_line"
    return kind, normalized != answer


def _measure(tok, kind, row, length, generation, preview):
    warnings = []
    detail = {"warnings": warnings}
    if kind == "sft":
        ids, labels = _call_tokenizer(chat_tokens, tok, row["messages"])
        targets = labels[1:]
        kept = targets[:length]
        masked = kept.count(-100)
        supervised = len(kept) - masked
        truncated = len(targets) - len(kept)
        metrics = {
            "target_tokens": len(targets),
            "masked_tokens": masked,
            "supervised_tokens": supervised,
            "truncated_tokens": truncated,
            "truncated_supervised_tokens": truncated - targets[length:].count(-100),
        }
        if truncated:
            warnings.append("sft_truncated")
        if not supervised:
            warnings.append("sft_zero_supervised")
        if preview:
            detail["mask"] = _mask(tok, ids, targets, length)
    elif kind == "dpo":
        user = {"role": "user", "content": checked_text(row, "prompt")}
        answers = []
        for key in ("chosen", "rejected"):
            msg = {"role": "assistant", "content": checked_text(row, key)}
            _, labels = _call_tokenizer(chat_tokens, tok, [user, msg])
            answers.append(labels[1:])
        chosen, rejected = answers
        prompt = chosen.count(-100) + 1  # include BOS
        metrics = {
            "prompt_tokens": prompt,
            "chosen_tokens": len(chosen) + 1 - prompt,
            "rejected_tokens": len(rejected) + 1 - prompt,
            "chosen_minus_rejected": len(chosen) - len(rejected),
        }
        if not all(dpo_fits(y, length) for y in answers):
            warnings.append("dpo_context_exceeded")
        elif chosen[:length] == rejected[:length]:
            warnings.append("dpo_identical_tokenized")
    elif kind == "grpo":
        prompt = _call_tokenizer(
            prompt_ids, tok, checked_text(row, "prompt"), chat=True
        )
        answer = checked_text(row, "answer")
        metrics = {
            "prompt_tokens": len(prompt),
            "answer_tokens": len(_call_tokenizer(tok.encode, answer).ids),
        }
        if not grpo_fits(len(prompt), length, generation):
            warnings.append("grpo_context_exceeded")
        detail["answer_format"], detail["changed"] = _answer_format(answer)
    else:
        size = len(_call_tokenizer(document_ids, tok, row["text"]))
        metrics = {"document_tokens": size}
        if size > length + 1:
            warnings.append("pretrain_long_document")
    return dict(detail, metrics=metrics)


def _stats(values):
    values.sort()
    n = len(values)
    return {
        "min": values[0],
        "max": values[-1],
        "mean": sum(values) / n,
        "p95": values[(95 * n - 1) // 100],
    }


def inspect(body: dict, info: dict, data: bytes) -> dict:
    kind = info["kind"]
    length = body.get("context_len", PRESETS["nano"].context_len)
    generation = None
    if kind == "grpo":
        generation = body.get(
            "max_new_tokens", GRPOConfig.model_fields["max_new_tokens"].default
        )
    empty = {
        "status": "unavailable",
        "context_len": length,
        "max_new_tokens": generation,
        "inspected_rows": 0,
        "skipped_rows": info["rows"],
        "stats": {},
        "warnings": [],
        "preview": [],
        "answer_formats": None,
    }
    try:
        tok = _call_tokenizer(load_tokenizer)
    except _TokenizationError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return dict(empty, reason="tokenizer_missing")
        return dict(empty, reason="tokenizer_invalid")

    values = defaultdict(list)
    counts = Counter()
    lines = defaultdict(list)
    formats = {
        "integer": 0,
        "decimal": 0,
        "single_line": 0,
        "multi_line": 0,
        "normalization_changed": 0,
    }
    preview = []
    inspected = 0
    calls_left, bytes_left = TOTAL_CALLS, TOTAL_BYTES
    for line, row in json_lines(Path("upload"), BytesIO(data)):
        calls, size = _cost(kind, row)
        if calls > min(ROW_CALLS, calls_left) or size > min(ROW_BYTES, bytes_left):
            continue
        calls_left -= calls
        bytes_left -= size
        show = line <= len(info["preview"])
        try:
            detail = _measure(tok, kind, row, length, generation, show)
        except _TokenizationError:
            return dict(empty, reason="tokenization_failed")
        inspected += 1
        for key, value in detail["metrics"].items():
            values[key].append(value)
        for code in detail["warnings"]:
            counts[code] += 1
            if counts[code] <= 20:
                lines[code].append(line)
        if kind == "grpo":
            formats[detail["answer_format"]] += 1
            formats["normalization_changed"] += detail.pop("changed")
        if show:
            preview.append(dict(line=line, **detail))
    skipped = info["rows"] - inspected
    return dict(
        empty,
        status="partial" if skipped else "ok",
        reason="budget_exceeded" if skipped else None,
        inspected_rows=inspected,
        skipped_rows=skipped,
        stats={key: _stats(v) for key, v in values.items()},
        warnings=[
            {"code": k, "count": n, "lines": lines[k]} for k, n in counts.items()
        ],
        preview=preview,
        answer_formats=formats if inspected and kind == "grpo" else None,
    )
