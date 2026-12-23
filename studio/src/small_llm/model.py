import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import PRESETS, ModelConfig

Cache = list[tuple[Tensor, Tensor]]


class RMSNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return (x * scale * self.weight).to(x.dtype)


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c: ModelConfig) -> None:
        super().__init__()
        self.dim = c.head_dim
        self.kv_width = c.n_kv_heads * self.dim
        self.qkv = nn.Linear(c.d_model, c.d_model + 2 * self.kv_width, bias=False)
        self.out = nn.Linear(c.d_model, c.d_model, bias=False)

    def project(
        self, x: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch, length, width = x.shape
        q, k, v = (
            part.view(batch, length, -1, self.dim).transpose(1, 2)
            for part in self.qkv(x).split([width, self.kv_width, self.kv_width], dim=-1)
        )
        return rotate(q, cos, sin), rotate(k, cos, sin), v

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, past: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        length = x.size(1)
        q, k, v = self.project(x, cos, sin)
        mask = None
        if past is not None:
            offset = past[0].size(2)
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
            # SDPA's default causal mask is upper-left aligned.
            if length > 1:
                mask = torch.ones(
                    length, k.size(2), device=x.device, dtype=torch.bool
                ).tril(offset)
        result = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=past is None,
            enable_gqa=q.size(1) != k.size(1),
        )
        return self.out(result.transpose(1, 2).reshape_as(x)), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        hidden = 64 * ((8 * width + 191) // 192)
        self.up = nn.Linear(width, hidden * 2, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate) * value)


class Block(nn.Module):
    def __init__(self, c: ModelConfig) -> None:
        super().__init__()
        self.before_attn = RMSNorm(c.d_model)
        self.attn = Attention(c)
        self.before_ff = RMSNorm(c.d_model)
        self.ff = SwiGLU(c.d_model)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, past: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        delta, kv = self.attn(self.before_attn(x), cos, sin, past)
        x = x + delta
        return x + self.ff(self.before_ff(x)), kv


class Transformer(nn.Module):
    def __init__(self, c: ModelConfig) -> None:
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02)
        if c.tie_weights:
            self.head.weight = self.embed.weight
        freq = c.rope_theta ** (-torch.arange(0, c.head_dim, 2).float() / c.head_dim)
        phase = torch.outer(torch.arange(c.context_len).float(), freq)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, ids: Tensor, cache: Cache | None = None) -> Tensor:
        """Passing an empty list enables in-place incremental caching."""
        offset = cache[0][0].size(2) if cache else 0
        end = offset + ids.size(1)
        if end > self.config.context_len:
            raise ValueError("context_len exceeded")
        x = self.embed(ids)
        updated = []
        for i, block in enumerate(self.blocks):
            x, kv = block(
                x,
                self.cos[offset:end],
                self.sin[offset:end],
                cache[i] if cache else None,
            )
            if cache is not None:
                updated.append(kv)
        if cache is not None:
            cache[:] = updated
        return self.head(self.norm(x))


@torch.inference_mode()
def inspect_attention(model: Transformer, ids: Tensor) -> Tensor:
    """Return causal probabilities [layer, query head, query, key] for one sequence."""
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    limit = min(64, model.config.context_len)
    if ids.ndim != 2 or ids.size(0) != 1 or not 1 <= ids.size(1) <= limit:
        raise ValueError(f"expected one sequence of 1..{limit} tokens")
    length = ids.size(1)
    cos, sin = model.cos[:length], model.sin[:length]
    future = torch.ones(length, length, dtype=torch.bool, device=cos.device).triu(1)
    x = model.embed(ids.to(cos.device))
    weights = []
    for block in model.blocks:
        attn = block.attn
        q, k, v = attn.project(block.before_attn(x), cos, sin)
        groups = q.size(1) // k.size(1)
        k = k.repeat_interleave(groups, dim=1)
        scores = (q.float() @ k.float().transpose(-1, -2)) * attn.dim**-0.5
        probs = scores.masked_fill(future, -torch.inf).softmax(-1)
        weights.append(probs[0])
        result = probs.to(v.dtype) @ v.repeat_interleave(groups, dim=1)
        x = x + attn.out(result.transpose(1, 2).reshape_as(x))
        x = x + block.ff(block.before_ff(x))
    return torch.stack(weights)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate(c: ModelConfig) -> dict[str, int]:
    with torch.device("meta"):
        count = parameter_count(Transformer(c))
    # FP32 weights, gradients and two Adam moments, excluding activations.
    return {
        "parameters": count,
        "training_state_bytes": count * 16,
        "bf16_kv_bytes_per_sequence": 4
        * c.context_len
        * c.n_layers
        * c.n_kv_heads
        * c.head_dim,
    }


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def environment() -> dict:
    device = device_name()
    info = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": device,
        "available": device == "cuda",
        "bf16": False,
        "sdpa": False,
        "presets": {k: v.model_dump() | estimate(v) for k, v in PRESETS.items()},
    }
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=props.name,
            vram=props.total_memory,
            arch=f"sm_{props.major}{props.minor}",
            bf16=torch.cuda.is_bf16_supported(),
        )
        try:
            q = torch.ones(
                1, 2, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True
            )
            out = F.scaled_dot_product_attention(q, q, q, is_causal=True)
            out.sum().backward()
            info["sdpa"] = bool(out.isfinite().all() and q.grad.isfinite().all())
        except RuntimeError as exc:
            info["error"] = str(exc)
    return info
