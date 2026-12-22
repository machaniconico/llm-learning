from pathlib import Path

import torch
from pydantic import TypeAdapter
from torch import Tensor, nn
from torch.nn import functional as F

from . import train_pretrain as training
from .config import LoRAConfig, RunID, SFTConfig
from .model import Transformer
from .tokenizer import fingerprint, load_tokenizer


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, cfg: LoRAConfig):
        super().__init__()
        if cfg.rank > min(base.in_features, base.out_features):
            raise ValueError("rank exceeds linear dimensions")
        self.base = base.requires_grad_(False)
        self.scale = cfg.alpha / cfg.rank
        self.dropout = nn.Dropout(cfg.dropout)
        self.A = nn.Parameter(base.weight.new_empty(cfg.rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, cfg.rank))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.scale * F.linear(
            F.linear(self.dropout(x), self.A), self.B
        )


def apply_lora(model: Transformer, cfg: LoRAConfig) -> Transformer:
    names = [
        f"blocks.{i}.{target}"
        for i in range(len(model.blocks))
        for target in cfg.targets
    ]
    layers = [model.get_submodule(name) for name in names]
    if any(
        not isinstance(m, nn.Linear) or cfg.rank > min(m.in_features, m.out_features)
        for m in layers
    ):
        raise ValueError("invalid LoRA target or rank")
    model.requires_grad_(False)
    for name, layer in zip(names, layers):
        model.set_submodule(name, LoRALinear(layer, cfg))
    return model


@torch.no_grad()
def merge_lora(model: Transformer) -> Transformer:
    with torch.autocast(model.embed.weight.device.type, enabled=False):
        for name, m in list(model.named_modules()):
            if isinstance(m, LoRALinear):
                weight = m.base.weight.float() + m.scale * (m.B.float() @ m.A.float())
                if not weight.isfinite().all():
                    raise ValueError("nonfinite merged weights")
                m.base.weight.copy_(weight)
                model.set_submodule(name, m.base)
    return model


def adapter_weights(model: Transformer) -> dict[str, Tensor]:
    return {
        k: v.detach() for k, v in model.named_parameters() if k.endswith((".A", ".B"))
    }


def save_adapter(path: Path, model: Transformer, state: dict) -> None:
    training.save(
        path,
        state
        | {
            "artifact_kind": "lora",
            "format_version": 1,
            "model": adapter_weights(model),
        },
    )


@torch.no_grad()
def restore_adapter(model: Transformer, state: dict) -> None:
    expected = adapter_weights(model)
    weights = state["model"]
    if (
        state.get("artifact_kind") != "lora"
        or state.get("format_version") != 1
        or not expected
        or not isinstance(weights, dict)
        or weights.keys() != expected.keys()
    ):
        raise ValueError("invalid adapter format or version")
    for k, w in weights.items():
        if (
            not isinstance(w, Tensor)
            or w.shape != expected[k].shape
            or w.dtype != expected[k].dtype
            or not w.isfinite().all()
        ):
            raise ValueError(f"invalid adapter tensor {k}")
    for k, w in weights.items():
        expected[k].copy_(w)


def load_adapter(path: Path, device: str = "cpu") -> Transformer:
    return _load_adapter(training.read_state(path), device)


def _load_adapter(state: dict, device: str) -> Transformer:
    cfg = SFTConfig.model_validate(state["train_config"])
    tok = load_tokenizer()
    source = training.checkpoint(cfg.source, cfg.source_which)
    if (
        not cfg.lora
        or state["tokenizer"] != fingerprint(tok)
        or state.get("identities", {}).get("source") != training.file_id(source)
    ):
        raise ValueError("adapter base/tokenizer mismatch")
    model = training.load_model(source, tok, device)
    if model.config.model_dump() != state["model_config"]:
        raise ValueError("adapter model mismatch")
    apply_lora(model, cfg.lora)
    restore_adapter(model, state)
    return model.eval()


def merge_adapter_run(adapter_run: str, run_id: str) -> Path:
    for name in (adapter_run, run_id):
        TypeAdapter(RunID).validate_python(name)
    out = training.checkpoint(run_id)
    if out.parent.exists():
        raise ValueError("output run exists")
    path = training.checkpoint(adapter_run, "adapter")
    state = training.read_state(path)
    model = merge_lora(_load_adapter(state, "cpu"))
    out.parent.mkdir(parents=True)
    try:
        training.save(
            out,
            {
                "artifact_kind": "lora_merged",
                "model": model.state_dict(),
                "model_config": state["model_config"],
                "train_config": state["train_config"],
                "step": state["step"],
                "tokenizer": state["tokenizer"],
                "optimizer": {},
                "scheduler": {},
                "rng": None,
                "cuda_rng": None,
                "best": state["best"],
                "metrics_offset": 0,
            },
        )
    except Exception:
        out.parent.rmdir()
        raise
    return out
