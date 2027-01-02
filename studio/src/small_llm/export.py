"""CPU-only export of Studio full-model snapshots."""

import errno
import json
import math
import os
import re
import shlex
import shutil
import stat
import struct
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import Field, PositiveInt
from tokenizers import Tokenizer, pre_tokenizers
from torch import Tensor

from .config import EXPORTS, ExportConfig, GenerateConfig, ModelConfig
from .model import Transformer
from .paths import confined, delete_tree, open_directory
from .tokenizer import BOS, EOS, PAD, SPECIAL, TOKENIZER, fingerprint, load_tokenizer
from .train_pretrain import checkpoint, file_id, read_state

Weights = dict[str, Tensor]

FILES = {
    "gguf": ["model.gguf"],
    "hf": [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors",
    ],
    "checkpoint": ["model.int8.pt", "tokenizer.json"],
}
DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
TOKEN_IDS = {"pad_token_id": PAD, "bos_token_id": BOS, "eos_token_id": EOS}


class Manifest(ExportConfig):
    created_at: float = Field(gt=0)
    step: int = Field(ge=0)
    path: str
    files: list[str]
    tokenizer: str = Field(pattern="^[0-9a-f]{64}$")
    model: ModelConfig
    source_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    source_weight_bytes: PositiveInt
    export_weight_bytes: PositiveInt
    artifact_bytes: PositiveInt
    cosine_similarity: float = Field(ge=-1, le=1)
    max_abs_diff: float = Field(ge=0)


@dataclass
class Metrics:
    size: int = 0
    dot: float = 0
    source_sq: float = 0
    restored_sq: float = 0
    maximum: float = 0

    def add(self, original: Tensor, restored: Tensor, size: int) -> None:
        self.size += size
        for x, y in zip(
            original.flatten().split(1 << 20),
            restored.flatten().split(1 << 20),
            strict=True,
        ):
            x, y = x.double(), y.double()
            self.dot += x.dot(y).item()
            self.source_sq += x.dot(x).item()
            self.restored_sq += y.dot(y).item()
            self.maximum = max(self.maximum, (x - y).abs().max().item())

    def cosine(self) -> float:
        if not self.source_sq or not self.restored_sq:
            return float(self.source_sq == self.restored_sq)
        return min(
            1.0, max(-1.0, self.dot / math.sqrt(self.source_sq * self.restored_sq))
        )


def _safe(path: Path) -> Path:
    if (
        path.is_absolute()
        or ".." in path.parts
        or any(p.is_symlink() for p in (path, *path.parents))
    ):
        raise ValueError(f"unsafe path: {path}")
    return path


def _config(state: dict, tok: Tokenizer) -> ModelConfig:
    c = ModelConfig.model_validate(state["model_config"], strict=True)
    if (
        tok.get_vocab_size() != c.vocab_size
        or fingerprint(tok) != state["tokenizer"]
        or any(tok.token_to_id(s) != i for i, s in enumerate(SPECIAL))
    ):
        raise ValueError("checkpoint model/tokenizer mismatch")
    return c


def _expected(c: ModelConfig) -> Weights:
    # Match the training architecture without allocating a second model.
    with torch.device("meta"):
        return Transformer(c).state_dict()


def _tensor(
    x: Tensor, shape: tuple[int, ...], dtype: torch.dtype | None = None
) -> Tensor:
    if (
        not isinstance(x, Tensor)
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.shape != shape
        or (x.dtype != dtype if dtype else not x.is_floating_point())
    ):
        raise ValueError("invalid tensor shape or dtype")
    if x.is_floating_point() and not x.float().isfinite().all():
        raise ValueError("nonfinite weight or overflow")
    return x.detach()


def _snapshot(path: Path) -> tuple[ModelConfig, Tokenizer, int, Weights]:
    state = read_state(path)
    try:
        tok = load_tokenizer(_safe(TOKENIZER))
    except OSError:
        raise
    except Exception as exc:
        raise ValueError(f"invalid tokenizer: {exc}") from exc
    c = _config(state, tok)
    w = state["model"]
    if (
        state.get("artifact_kind") == "lora"
        or not isinstance(w, dict)
        or len(w) != 3 + 6 * c.n_layers
        or type(state["step"]) is not int
        or state["step"] < 0
    ):
        raise ValueError("expected full checkpoint")
    expected = _expected(c)
    if w.keys() != expected.keys():
        raise ValueError("unexpected model keys")
    for name, ref in expected.items():
        w[name] = _tensor(w[name], ref.shape)
    if c.tie_weights and not torch.equal(w.pop("head.weight"), w["embed.weight"]):
        raise ValueError("tied weights differ")
    return c, tok, state["step"], {k: v.float() for k, v in w.items()}


def _mapped(
    c: ModelConfig, w: Weights, gguf: bool
) -> Iterator[tuple[str, Tensor, int]]:
    """Yield target names, Studio views and number of heads requiring GGML interleaving."""

    def entry(g, h, x, heads=0):
        return (g if gguf else h) + ".weight", x, heads if gguf else 0

    yield entry("token_embd", "model.embed_tokens", w["embed.weight"])
    yield entry("output_norm", "model.norm", w["norm.weight"])
    if not c.tie_weights:
        yield entry("output", "lm_head", w["head.weight"])
    kv = c.n_kv_heads * c.head_dim
    for i in range(c.n_layers):
        g, h, b = f"blk.{i}.", f"model.layers.{i}.", f"blocks.{i}."
        for src, gg, hf in [
            ("before_attn", "attn_norm", "input_layernorm"),
            ("before_ff", "ffn_norm", "post_attention_layernorm"),
            ("attn.out", "attn_output", "self_attn.o_proj"),
            ("ff.down", "ffn_down", "mlp.down_proj"),
        ]:
            yield entry(g + gg, h + hf, w[b + src + ".weight"])
        parts = w[b + "attn.qkv.weight"].split([c.d_model, kv, kv])
        for key, x, heads in zip(
            "qkv", parts, (c.n_heads, c.n_kv_heads, 0), strict=True
        ):
            yield entry(g + "attn_" + key, h + "self_attn." + key + "_proj", x, heads)
        for key, x in zip(("gate", "up"), w[b + "ff.up.weight"].chunk(2), strict=True):
            yield entry(g + "ffn_" + key, h + "mlp." + key + "_proj", x)


def _cast(x: Tensor, precision: str) -> Tensor:
    y = x.to(DTYPES[precision]).contiguous()
    if not y.isfinite().all():
        raise ValueError(f"{precision} overflow")
    return y


def _round(x: Tensor) -> Tensor:
    """Round ties away from zero without rounding values just below 0.5 up."""
    a = x.abs()
    whole = a.floor()
    return ((whole + (a - whole >= 0.5)) * x.sign()).clamp(-127, 127).to(torch.int8)


def _save_int8(
    path: Path, c: ModelConfig, w: Weights, tok: Tokenizer, metrics: Metrics
) -> None:
    weights, scales = {}, {}
    for name, x in w.items():
        if x.ndim == 1:
            weights[name] = x.clone()
            metrics.add(x, x, x.nbytes)
            continue
        peak = x.abs().amax(1, keepdim=True)
        scale = (peak / 127).masked_fill(peak == 0, 1)
        if (scale == 0).any():
            raise ValueError("INT8 scale underflow")
        q = _round(x / scale)
        weights[name], scales[name] = q, scale
        metrics.add(x, q * scale, q.nbytes + scale.nbytes)
    torch.save(
        {
            "version": 1,
            "model_config": c.model_dump(),
            "tokenizer": fingerprint(tok),
            "weights": weights,
            "scales": scales,
        },
        path / "model.int8.pt",
    )


def load_int8_checkpoint(path: Path, tok: Tokenizer, device: str) -> Transformer:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        c = _config(state, tok)
        weights, scales = state["weights"], state["scales"]
        if (
            type(state["version"]) is not int
            or state["version"] != 1
            or not isinstance(weights, dict)
            or not isinstance(scales, dict)
            or len(weights) != 3 + 6 * c.n_layers - int(c.tie_weights)
        ):
            raise ValueError("invalid INT8 checkpoint")
        expected = _expected(c)
        if c.tie_weights:
            del expected["head.weight"]
        if weights.keys() != expected.keys() or scales.keys() != {
            k for k, v in expected.items() if v.ndim == 2
        }:
            raise ValueError("invalid INT8 keys")
        for name, ref in expected.items():
            if ref.ndim == 2:
                q = _tensor(weights[name], ref.shape, torch.int8)
                scale = _tensor(scales[name], (ref.size(0), 1), torch.float32)
                if (scale <= 0).any() or (q == -128).any():
                    raise ValueError("invalid INT8 values")
                weights[name] = q * scale
            _tensor(weights[name], ref.shape, torch.float32)
        if c.tie_weights:
            weights["head.weight"] = weights["embed.weight"]
    except (OSError, ValueError):
        raise
    except Exception as exc:
        raise ValueError("invalid INT8 checkpoint") from exc
    model = Transformer(c).float()
    model.load_state_dict(weights)
    return model.to(device).eval()


def _json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def hf_configs(c: ModelConfig, w: Weights, precision: str) -> dict:
    gen = GenerateConfig().model_dump()
    gen["max_new_tokens"] = gen.pop("max_tokens")
    return {
        "config.json": dict(
            model_type="llama",
            architectures=["LlamaForCausalLM"],
            vocab_size=c.vocab_size,
            hidden_size=c.d_model,
            intermediate_size=w["blocks.0.ff.down.weight"].size(1),
            num_hidden_layers=c.n_layers,
            num_attention_heads=c.n_heads,
            num_key_value_heads=c.n_kv_heads,
            head_dim=c.head_dim,
            max_position_embeddings=c.context_len,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            attention_bias=False,
            mlp_bias=False,
            tie_word_embeddings=c.tie_weights,
            dtype=str(DTYPES[precision]).split(".")[-1],
            rope_parameters={"rope_type": "default", "rope_theta": c.rope_theta},
            **TOKEN_IDS,
        ),
        "tokenizer_config.json": {
            "tokenizer_class": "TokenizersBackend",
            "pad_token": SPECIAL[PAD],
            "bos_token": SPECIAL[BOS],
            "eos_token": SPECIAL[EOS],
            "additional_special_tokens": SPECIAL[3:],
            "model_max_length": c.context_len,
            "clean_up_tokenization_spaces": False,
        },
        "generation_config.json": dict(do_sample=True, **gen, **TOKEN_IDS),
    }


def _hf(
    path: Path, c: ModelConfig, w: Weights, precision: str, metrics: Metrics
) -> None:
    for name, data in hf_configs(c, w, precision).items():
        _json(path / name, data)
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    tensors = list(_mapped(c, w, False))
    for name, x, _ in tensors:
        end = offset + x.numel() * DTYPES[precision].itemsize
        header[name] = {
            "dtype": precision.upper(),
            "shape": list(x.shape),
            "data_offsets": [offset, end],
        }
        offset = end
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with (path / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for _, x, _ in tensors:
            y = _cast(x, precision)
            metrics.add(x, y.float(), y.nbytes)
            if precision == "bf16":
                y = y.view(torch.uint16)
            array = y.numpy()
            array.astype(array.dtype.newbyteorder("<"), copy=False).tofile(f)


def _string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _metadata(c: ModelConfig, w: Weights, tok: Tokenizer, cfg: ExportConfig) -> dict:
    data = json.loads(tok.to_str())
    model = data["model"]
    pre = data["pre_tokenizer"] or {}
    if (
        model["type"] != "BPE"
        or pre.get("type") != "ByteLevel"
        or pre.get("add_prefix_space")
        or not pre.get("use_regex")
        or (data["decoder"] or {}).get("type") != "ByteLevel"
        or any(
            data[k] is not None
            for k in ("normalizer", "post_processor", "padding", "truncation")
        )
        or any(
            model.get(k)
            for k in (
                "dropout",
                "unk_token",
                "continuing_subword_prefix",
                "end_of_word_suffix",
                "byte_fallback",
                "ignore_merges",
            )
        )
        or [t["content"] for t in data["added_tokens"]] != SPECIAL
        or not all(
            t["special"]
            and not any(t[k] for k in ("lstrip", "rstrip", "single_word", "normalized"))
            for t in data["added_tokens"]
        )
        or not set(pre_tokenizers.ByteLevel.alphabet()) <= model["vocab"].keys()
        or model["vocab"] != tok.get_vocab()
        or set(model["vocab"].values()) != set(range(c.vocab_size))
    ):
        raise ValueError("GGUF requires Studio ByteLevel BPE")
    tokens = [tok.id_to_token(i) for i in range(c.vocab_size)]
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    types = [3] * len(SPECIAL) + [1] * (len(tokens) - len(SPECIAL))
    meta = {
        "general.architecture": "llama",
        "general.name": cfg.export_name,
        "general.alignment": 32,
        "general.file_type": {"f32": 0, "f16": 1, "q8_0": 7, "q4_0": 2}[cfg.precision],
        "llama.context_length": c.context_len,
        "llama.embedding_length": c.d_model,
        "llama.block_count": c.n_layers,
        "llama.feed_forward_length": w["blocks.0.ff.down.weight"].size(1),
        "llama.vocab_size": c.vocab_size,
        "llama.attention.head_count": c.n_heads,
        "llama.attention.head_count_kv": c.n_kv_heads,
        "llama.attention.layer_norm_rms_epsilon": 1e-6,
        "llama.rope.dimension_count": c.head_dim,
        "llama.rope.freq_base": float(c.rope_theta),
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "gpt-2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.token_type": types,
        **{"tokenizer.ggml." + k: v for k, v in TOKEN_IDS.items()},
        "tokenizer.ggml.padding_token_id": PAD,
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.add_space_prefix": False,
    }
    if cfg.precision in ("q8_0", "q4_0"):
        meta["general.quantization_version"] = 2
    return meta


def _kv(value: str | list | float | bool) -> bytes:
    if isinstance(value, list):
        numbers = bool(value) and isinstance(value[0], int)
        return struct.pack("<IIQ", 9, 5 if numbers else 8, len(value)) + (
            np.asarray(value, dtype="<i4").tobytes()
            if numbers
            else b"".join(map(_string, value))
        )
    if isinstance(value, str):
        return struct.pack("<I", 8) + _string(value)
    tag, fmt = {int: (4, "I"), float: (6, "f"), bool: (7, "?")}[type(value)]
    try:
        return struct.pack("<I" + fmt, tag, value)
    except (OverflowError, struct.error) as exc:
        raise ValueError("GGUF metadata overflow") from exc


def _q8(x: Tensor) -> tuple[np.ndarray, Tensor]:
    blocks = x.reshape(-1, 32)
    d = blocks.abs().amax(1, keepdim=True) / 127
    # Encode with FP32 d, measure error with the actual on-disk FP16 scale.
    stored = _cast(d, "f16")
    zero = stored == 0
    q = _round(blocks / d.masked_fill(zero, 1)).masked_fill(zero, 0)
    raw = np.empty((len(blocks), 34), dtype=np.int8)
    raw[:, :2] = stored.numpy().astype("<f2", copy=False).view(np.int8)
    raw[:, 2:] = q.numpy()
    return raw, (q * stored.float()).reshape_as(x)


def _q4(x: Tensor) -> tuple[np.ndarray, Tensor]:
    blocks = x.reshape(-1, 32)
    peak = blocks.gather(1, blocks.abs().argmax(1, keepdim=True))
    d = peak / -8.0
    stored = _cast(d, "f16")
    zero = stored == 0
    stored.masked_fill_(zero, 0)
    q = (blocks / d.masked_fill(zero, 1) + 8.5).floor().clamp_(0, 15)
    q.masked_fill_(zero, 8)
    codes = q.to(torch.uint8)
    raw = np.empty((len(blocks), 18), dtype=np.uint8)
    raw[:, :2] = stored.numpy().astype("<f2", copy=False).view(np.uint8)
    raw[:, 2:] = (codes[:, :16] | (codes[:, 16:] << 4)).numpy()
    return raw, ((q - 8) * stored.float()).reshape_as(x)


def _gguf(
    path: Path,
    c: ModelConfig,
    w: Weights,
    tok: Tokenizer,
    cfg: ExportConfig,
    metrics: Metrics,
) -> None:
    tensors = list(_mapped(c, w, True))
    meta = _metadata(c, w, tok, cfg)
    with (path / "model.gguf").open("wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
        for k, v in meta.items():
            f.write(_string(k) + _kv(v))
        offset = 0
        layout = []
        for name, x, heads in tensors:
            kind = (
                {"f32": 0, "f16": 1, "q4_0": 2, "q8_0": 8}[cfg.precision]
                if x.ndim == 2
                else 0
            )
            if kind in (2, 8):
                if x.size(1) % 32:
                    raise ValueError(
                        f"{cfg.precision.upper()} requires row width divisible by 32"
                    )
                size = x.numel() // 32 * (18 if kind == 2 else 34)
            else:
                size = x.numel() * (2 if kind else 4)
            f.write(
                _string(name)
                + struct.pack(
                    "<I" + "Q" * x.ndim + "IQ", x.ndim, *reversed(x.shape), kind, offset
                )
            )
            layout.append((x, heads, kind, size))
            offset += size + (-size % 32)
        for x, heads, kind, size in layout:
            f.write(bytes(-f.tell() % 32))
            y = x
            if heads:
                y = (
                    x.reshape(heads, 2, c.head_dim // 2, -1)
                    .swapaxes(1, 2)
                    .reshape_as(x)
                )
            if kind == 2:
                raw, restored = _q4(y)
            elif kind == 8:
                raw, restored = _q8(y)
            else:
                cast = _cast(y, "f16" if kind else "f32")
                raw = cast.numpy().astype("<f2" if kind else "<f4", copy=False)
                restored = cast.float()
            raw.tofile(f)
            if heads:
                restored = (
                    restored.reshape(heads, c.head_dim // 2, 2, -1)
                    .swapaxes(1, 2)
                    .reshape_as(x)
                )
            metrics.add(x, restored, size)


def _destination(cfg: ExportConfig) -> Path:
    dest = _safe(EXPORTS / cfg.export_name)
    if dest.exists():
        raise FileExistsError(f"export already exists: {cfg.export_name}")
    return dest


@torch.no_grad()
def export_model(cfg: ExportConfig) -> dict:
    dest = _destination(cfg)
    source = _safe(checkpoint(cfg.run_id, cfg.which))
    source_sha256 = file_id(source)
    c, tok, step, w = _snapshot(source)
    if _safe(EXPORTS).exists() and not EXPORTS.is_dir():
        raise ValueError("expected exports directory")
    EXPORTS.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=EXPORTS))
    try:
        metrics = Metrics()
        if cfg.format == "gguf":
            _gguf(tmp, c, w, tok, cfg, metrics)
        else:
            (tmp / "tokenizer.json").write_text(tok.to_str(), encoding="utf-8")
            if cfg.format == "hf":
                _hf(tmp, c, w, cfg.precision, metrics)
            else:
                _save_int8(tmp, c, w, tok, metrics)
        files = FILES[cfg.format]
        manifest = Manifest(
            **cfg.model_dump(),
            created_at=time.time(),
            step=step,
            path=str(dest),
            model=c,
            tokenizer=fingerprint(tok),
            files=files,
            source_sha256=source_sha256,
            source_weight_bytes=sum(x.nbytes for x in w.values()),
            export_weight_bytes=metrics.size,
            artifact_bytes=sum((tmp / n).stat().st_size for n in files),
            cosine_similarity=metrics.cosine(),
            max_abs_diff=metrics.maximum,
        ).model_dump()
        _json(tmp / "manifest.json", manifest)
        _destination(cfg)
        try:
            tmp.rename(dest)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(
                    f"export already exists: {cfg.export_name}"
                ) from exc
            raise
        return manifest
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def _validated_manifest(name: str, data: bytes, entries: set[str] | None) -> Manifest:
    m = Manifest.model_validate_json(data, strict=True)
    if (
        name != m.export_name
        or m.path != str(EXPORTS / name)
        or m.files != FILES[m.format]
        or (entries is not None and entries != {"manifest.json", *m.files})
    ):
        raise ValueError("invalid export files or manifest")
    return m


def read_export(name: str, *, strict_files: bool = False) -> Manifest:
    path = _safe(EXPORTS / name)
    confined(path, EXPORTS)
    if not path.exists():
        raise FileNotFoundError(path)
    file = _safe(path / "manifest.json")
    if not file.is_file():
        raise ValueError("missing export manifest")
    entries = {p.name for p in path.iterdir()} if strict_files else None
    m = _validated_manifest(name, file.read_bytes(), entries)
    if (
        not all(_safe(path / n).is_file() for n in m.files)
        or sum((path / n).stat().st_size for n in m.files) != m.artifact_bytes
    ):
        raise ValueError("invalid export files or manifest")
    return m


def _modelfile(manifest: Manifest) -> str:
    return (
        "# 書き出し先で model.gguf と同じディレクトリに置く場合の相対パスです。\n"
        "FROM ./model.gguf\n"
        f"PARAMETER num_ctx {manifest.model.context_len}\n"
        "PARAMETER temperature 0.7\n"
        "PARAMETER top_p 0.9\n"
        'PARAMETER stop "<|end|>"\n'
        "SYSTEM あなたは Small LLM Studio で学習した言語モデルです。日本語で簡潔に答えてください。\n"
    )


class ExportChanged(ValueError):
    pass


def _copy_gguf(source, destination: Path, size: int) -> None:
    with destination.open("xb") as output:
        while size:
            chunk = source.read(min(size, 1024 * 1024))
            if not chunk:
                raise ValueError("truncated GGUF")
            output.write(chunk)
            size -= len(chunk)


def stage_gguf(name: str, created_at: float, destination: Path) -> None:
    """Pin both files and verify their identities again after the bounded copy."""
    if not name or Path(name).name != name or name == "..":
        raise ValueError("invalid export name")
    confined(EXPORTS / name, EXPORTS)
    with ExitStack() as stack:
        try:
            root = open_directory(EXPORTS)
            stack.callback(os.close, root)
            folder = os.open(
                name, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=root
            )
            stack.callback(os.close, folder)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise ValueError("invalid export directory") from exc

        def artifact_entries():
            return set(os.listdir(folder)) - {"Modelfile"}

        def regular(filename):
            original = os.stat(filename, dir_fd=folder, follow_symlinks=False)
            if not stat.S_ISREG(original.st_mode):
                raise ValueError("expected regular file")
            fd = os.open(
                filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder
            )
            stream = stack.enter_context(os.fdopen(fd, "rb", buffering=0))
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not os.path.samestat(original, info):
                raise ValueError("expected regular file")
            return stream, info

        try:
            metadata, before = regular("manifest.json")
            model, info = regular("model.gguf")
            m = _validated_manifest(name, metadata.read(), artifact_entries())
            if m.format != "gguf" or info.st_size != m.artifact_bytes:
                raise ValueError("invalid GGUF")
            if m.created_at != created_at:
                raise ExportChanged
        except OSError as exc:
            raise ValueError("invalid export files") from exc

        _copy_gguf(model, destination / "model.gguf", m.artifact_bytes)
        (destination / "Modelfile").write_text(_modelfile(m), encoding="utf-8")
        try:
            for filename, original in (("manifest.json", before), ("model.gguf", info)):
                current = os.stat(filename, dir_fd=folder, follow_symlinks=False)
                if (
                    not os.path.samestat(original, current)
                    or original.st_ctime_ns != current.st_ctime_ns
                    or original.st_size != current.st_size
                ):
                    raise ValueError("export file changed")
            if (
                artifact_entries() != {"manifest.json", *m.files}
                or not os.path.samestat(
                    os.fstat(folder), os.stat(name, dir_fd=root, follow_symlinks=False)
                )
                or not os.path.samestat(os.fstat(root), EXPORTS.lstat())
            ):
                raise ValueError("export directory changed")
        except OSError as exc:
            raise ValueError("export changed") from exc


def build_ollama_guide(manifest: Manifest) -> dict:
    if manifest.format != "gguf":
        raise ValueError("Ollama requires a GGUF export")
    directory = _safe(EXPORTS / manifest.export_name).absolute()
    tag = re.sub(r"[^a-z0-9._-]+", "-", manifest.export_name.lower())
    tag = re.sub("-+", "-", tag).rstrip("._-")
    if not tag or not tag[0].isalnum():
        tag = "small-llm-" + (tag.lstrip("._-") or "model")
    quoted = shlex.quote(tag)
    return {
        "export_name": manifest.export_name,
        "format": manifest.format,
        "precision": manifest.precision,
        "model_tag": tag,
        "gguf_path": str(directory / "model.gguf"),
        "export_dir": str(directory),
        "export_created_at": manifest.created_at,
        "modelfile": _modelfile(manifest),
        "commands": {
            "cd": f"cd {shlex.quote(str(directory))}",
            "create": f"ollama create {quoted} -f Modelfile",
            "run": f"ollama run {quoted}",
            "show": f"ollama show {quoted}",
        },
        "notes": [
            "Q4_0 は容量重視の 4 ビット、Q8_0 は精度を保ちやすい 8 ビット、F16 は 16 ビット浮動小数点形式です。",
            "独自アーキテクチャやトークナイザーは Ollama のバージョンによって読み込めない場合があります。",
            "Studio から登録する場合、ここで保存した Modelfile は無視され、登録用の Modelfile が別途生成されます。",
        ],
    }


def delete_export(name: str) -> None:
    delete_tree(EXPORTS, name)


def list_exports() -> list[dict]:
    if not _safe(EXPORTS).exists():
        return []
    items = []
    for path in EXPORTS.iterdir():
        if path.name.startswith("."):
            continue
        try:
            items.append(read_export(path.name, strict_files=False).model_dump())
        except (OSError, ValueError):
            continue
    return sorted(items, key=lambda m: m["created_at"], reverse=True)


def export_tokenizer(m: Manifest) -> Tokenizer:
    try:
        tok = load_tokenizer(Path(m.path) / "tokenizer.json")
    except OSError:
        raise
    except Exception as exc:
        raise ValueError("invalid export tokenizer") from exc
    if fingerprint(tok) != m.tokenizer or tok.get_vocab_size() != m.model.vocab_size:
        raise ValueError("export tokenizer mismatch")
    return tok


def validate_export_weights(m: Manifest) -> None:
    weights = _expected(m.model)
    if m.model.tie_weights:
        del weights["head.weight"]
    params = list(weights.values())
    if sum(p.nbytes for p in params) != m.source_weight_bytes:
        raise ValueError("invalid source weight size")
    if m.format == "checkpoint":
        size = sum(
            p.nbytes if p.ndim == 1 else p.numel() + 4 * p.size(0) for p in params
        )
    else:
        from safetensors import SafetensorError, safe_open

        path = Path(m.path)
        for name, config in hf_configs(m.model, weights, m.precision).items():
            if json.loads((path / name).read_bytes()) != config:
                raise ValueError(f"invalid HF {name}")
        size = 0
        try:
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
        except SafetensorError as exc:
            raise ValueError("invalid HF weights") from exc
    if size != m.export_weight_bytes:
        raise ValueError("invalid export weight size")


def load_export_model(
    m: Manifest, tok: Tokenizer, device: str, transformers
) -> torch.nn.Module:
    path = Path(m.path)
    if m.format == "checkpoint":
        model = load_int8_checkpoint(path / "model.int8.pt", tok, device)
        if model.config != m.model:
            raise ValueError("INT8 model mismatch")
        return model
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype="auto",
    )
    expected = hf_configs(m.model, _expected(m.model), m.precision)["config.json"]
    if model.dtype != DTYPES[m.precision] or any(
        getattr(model.config, key, None) != value
        for key, value in expected.items()
        if key not in ("dtype", "rope_parameters")
    ):
        raise ValueError("HF model mismatch")
    return model.to(device).eval()
