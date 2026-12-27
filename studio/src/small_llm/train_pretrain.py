import hashlib
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Any

import torch
from tokenizers import Tokenizer
from torch import Tensor, nn
from torch.nn import functional as F

from .config import (
    RUNS,
    DPOConfig,
    GenerateConfig,
    GRPOConfig,
    ModelConfig,
    PreferenceConfig,
    SFTConfig,
    TrainConfig,
    preset_config,
)
from .data import Batch, Batches
from .generate import generate
from .model import Transformer, device_name
from .tokenizer import BOS, fingerprint, load_tokenizer

Sampler = Callable[[int], Batch]
State = dict[str, Any]


def lr_at(step: int, peak: float, warmup: int, total: int) -> float:
    """One-based updates. With no warmup, start at the peak."""
    if warmup and step <= warmup:
        return peak * step / warmup
    start = max(1, warmup)
    fraction = min(1, (step - start) / max(1, total - start))
    return peak * (0.55 + 0.45 * math.cos(math.pi * fraction))


def optimizer_for(model: Transformer, lr: float) -> torch.optim.AdamW:
    groups = [
        {
            "params": [
                p
                for p in model.parameters()
                if p.requires_grad and (p.ndim == 2) == decay
            ],
            "weight_decay": 0.1 if decay else 0.0,
        }
        for decay in (True, False)
    ]
    return torch.optim.AdamW(
        groups, lr=lr, betas=(0.9, 0.95), fused=model.embed.weight.is_cuda
    )


def checkpoint(run_id: str, which: str = "latest") -> Path:
    return RUNS / run_id / f"{which}.pt"


def read_state(path: Path) -> State:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        ModelConfig.model_validate(state["model_config"])
        if (
            not {
                "model",
                "optimizer",
                "scheduler",
                "rng",
                "cuda_rng",
                "step",
                "metrics_offset",
                "best",
                "tokenizer",
                "train_config",
            }
            <= state.keys()
        ):
            raise ValueError("missing fields")
        return state
    except Exception as exc:
        raise ValueError(f"invalid checkpoint {path}: {exc}") from exc


def load_model(
    path: Path,
    tok: Tokenizer,
    device: str,
    expected: ModelConfig | None = None,
    *,
    expected_step: int | None = None,
) -> Transformer:
    state = read_state(path)
    if expected_step is not None and (
        type(state["step"]) is not int or state["step"] != expected_step
    ):
        raise ValueError("checkpoint step changed, re-export the model")
    c = ModelConfig.model_validate(
        state["model_config"], strict=expected_step is not None
    )
    if (
        (expected and c != expected)
        or c.vocab_size != tok.get_vocab_size()
        or state["tokenizer"] != fingerprint(tok)
    ):
        raise ValueError("checkpoint model/tokenizer mismatch")
    model = Transformer(c)
    try:
        model.load_state_dict(state["model"])
    except RuntimeError as exc:
        raise ValueError(f"checkpoint weights mismatch: {exc}") from exc
    return model.to(device)


def batch_loss(model: nn.Module, batch: Batch, device: str) -> Tensor:
    x, y = (t.to(device) for t in batch)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)


@torch.no_grad()
def validate(model: nn.Module, batches: Sampler, size: int, device: str) -> float:
    model.eval()
    losses = [batch_loss(model, batches(size), device) for _ in range(4)]
    model.train()
    return torch.stack(losses).mean().item()


def save(path: Path, state: State) -> None:
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def file_id(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reference_path(cfg: PreferenceConfig) -> Path:
    which = cfg.reference_which or ("latest" if cfg.reference else cfg.source_which)
    return checkpoint(cfg.reference or cfg.source, which)


def preference_models(
    cfg: PreferenceConfig, device: str
) -> tuple[Tokenizer, Transformer, Transformer]:
    torch.manual_seed(cfg.seed)
    tok = load_tokenizer()
    policy = load_model(checkpoint(cfg.source, cfg.source_which), tok, device)
    reference = load_model(reference_path(cfg), tok, device, policy.config)
    return tok, policy, reference.eval().requires_grad_(False)


def backward(loss: Tensor, accum: int) -> None:
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    (loss / accum).backward()


def update(network: nn.Module, optimizer: torch.optim.Optimizer, clip: float) -> None:
    nn.utils.clip_grad_norm_(network.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()


def fit(
    cfg: TrainConfig | SFTConfig | DPOConfig | GRPOConfig,
    model: Transformer,
    tok: Tokenizer,
    train: Sampler | None = None,
    val: Sampler | None = None,
    stop: Event | None = None,
    device: str = "cpu",
    *,
    train_step: Callable[[nn.Module, torch.optim.Optimizer], tuple[dict, int]]
    | None = None,
    evaluate_step: Callable[[nn.Module], float] | None = None,
) -> None:
    from .lora import restore_adapter, save_adapter

    config = cfg.model_dump(mode="json")
    identities = {}
    kind = None
    if isinstance(cfg, SFTConfig) and not cfg.lora:
        config.pop("lora")
        if cfg.source_which == "latest":
            config.pop("source_which")
    elif isinstance(cfg, (SFTConfig, PreferenceConfig)):
        source = checkpoint(cfg.source, cfg.source_which)
        identities = {"source": file_id(source), "dataset": file_id(cfg.dataset)}
        kind = "lora"
        if isinstance(cfg, PreferenceConfig):
            kind = "grpo" if isinstance(cfg, GRPOConfig) else "dpo"
            ref = reference_path(cfg)
            identities["reference"] = (
                identities["source"] if ref == source else file_id(ref)
            )
    path = checkpoint(cfg.run_id, "adapter" if kind == "lora" else "latest")
    metrics = path.parent / "metrics.jsonl"
    optimizer = optimizer_for(model, cfg.lr)
    network = torch.compile(model) if cfg.compile else model
    start = 0
    maximize = kind == "grpo"
    best = -math.inf if maximize else math.inf
    optimizer_steps = 0
    schedule = {"peak": cfg.lr, "warmup": cfg.warmup, "total": cfg.max_steps}
    if cfg.resume:
        state = read_state(path)
        try:
            if (
                state.get("artifact_kind") != kind
                or state.get("identities", {}) != identities
            ):
                raise ValueError("artifact kind or input identity mismatch")
            optimizer_steps = state.get("optimizer_steps", 0)
            previous = state["train_config"]
            if any(
                previous.get(k) != config.get(k)
                for k in previous.keys() | config.keys()
                if k not in {"max_steps", "resume"}
            ):
                raise ValueError("training settings changed")
            if state["model_config"] != model.config.model_dump() or state[
                "tokenizer"
            ] != fingerprint(tok):
                raise ValueError("model/tokenizer mismatch")
            if kind == "lora":
                restore_adapter(model, state)
            else:
                model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            schedule = state["scheduler"]
            if (
                not isinstance(schedule, dict)
                or set(schedule) != {"peak", "warmup", "total"}
                or schedule["total"] < 1
            ):
                raise ValueError("invalid scheduler")
            if state["step"] < 1 or state["metrics_offset"] < 1:
                raise ValueError("invalid checkpoint position")
            start, best = state["step"], state["best"]
            if (
                start > cfg.max_steps
                or metrics.stat().st_size < state["metrics_offset"]
            ):
                raise ValueError("step or metrics mismatch")
            torch.set_rng_state(state["rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"])
            with metrics.open("r+b") as log:
                log.truncate(state["metrics_offset"])
        except Exception as exc:
            raise ValueError(f"cannot resume checkpoint {path}: {exc}") from exc
        del state
    elif any(
        (path.parent / name).exists()
        for name in ("adapter", "adapter.pt", "latest.pt", "best.pt")
    ):
        raise ValueError("run exists, use --resume or another run_id")

    path.parent.mkdir(parents=True, exist_ok=True)
    with metrics.open("ab" if cfg.resume else "wb") as log:
        for step in range(start + 1, cfg.max_steps + 1):
            if stop and stop.is_set():
                break
            begin = time.perf_counter()
            model.train()
            lr = lr_at(step, **schedule)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if train_step:
                row, tokens = train_step(network, optimizer)
                if maximize:
                    optimizer_steps += row["optimizer_steps"]
                    row["optimizer_steps"] = optimizer_steps
            else:
                assert train is not None
                optimizer.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device=device)
                tokens = 0
                for _ in range(cfg.grad_accum):
                    batch = train(cfg.batch_size)
                    tokens += batch[0].numel()
                    loss = batch_loss(network, batch, device)
                    backward(loss, cfg.grad_accum)
                    total_loss += loss.detach() / cfg.grad_accum
                update(model, optimizer, cfg.grad_clip)
                row = {"loss": total_loss.item()}
                if kind == "lora":
                    row["trainable_params"] = sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    )
            row.update(
                step=step,
                lr=lr,
                tokens_per_second=tokens / (time.perf_counter() - begin),
                vram=torch.cuda.memory_allocated() if device == "cuda" else 0,
            )
            evaluate = step % cfg.eval_interval == 0 or step == cfg.max_steps
            improved = False
            if evaluate:
                if evaluate_step:
                    network.eval()
                    with torch.no_grad():
                        score = evaluate_step(network)
                else:
                    assert val is not None
                    score = validate(network, val, cfg.batch_size, device)
                    row["sample"] = "".join(
                        t["text"]
                        for t in generate(
                            model, tok, [BOS], GenerateConfig(max_tokens=24)
                        )
                    )
                row["val_reward" if maximize else "val_loss"] = score
                improved = score > best if maximize else score < best
                if improved:
                    best = score
            log.write(
                (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
            )
            log.flush()
            stopping = stop is not None and stop.is_set()
            if evaluate or stopping:
                snapshot = {
                    "model_config": model.config.model_dump(),
                    "train_config": config,
                    "tokenizer": fingerprint(tok),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": schedule,
                    "step": step,
                    "best": best,
                    "metrics_offset": log.tell(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()
                    if device == "cuda"
                    else None,
                }
                if kind:
                    snapshot.update(artifact_kind=kind, identities=identities)
                if maximize:
                    snapshot["optimizer_steps"] = optimizer_steps
                if kind == "lora":
                    save_adapter(path, model, snapshot)
                else:
                    snapshot["model"] = model.state_dict()
                    save(path, snapshot)
                if improved and kind != "lora":
                    save(checkpoint(cfg.run_id, "best"), snapshot)
            if stopping:
                break


def pretrain(
    cfg: TrainConfig, stop: Event | None = None, device: str | None = None
) -> None:
    device = device or device_name()
    torch.manual_seed(cfg.seed)
    tok = load_tokenizer()
    c = preset_config(cfg.preset, tok.get_vocab_size())
    train, val = (Batches(split, c.context_len, tok) for split in ("train", "val"))
    fit(cfg, Transformer(c).to(device), tok, train, val, stop, device)
