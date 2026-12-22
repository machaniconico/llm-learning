import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .config import RUNS, HFSFTConfig
from .data import Batch, json_lines, split_rows
from .model import device_name
from .train_pretrain import backward, file_id, lr_at, update

LOCAL = {"local_files_only": True, "trust_remote_code": False}


def hf_modules():
    try:
        import peft
        import transformers
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError(
            "HF dependencies missing. Run uv sync --extra hf or uv run --extra hf"
        ) from exc
    return transformers, peft, load_file


def snapshot_id(path: Path) -> dict:
    if not path.is_dir():
        raise FileNotFoundError(path)
    return {
        str(p.relative_to(path)): file_id(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
        and p.suffix in {".json", ".safetensors", ".jinja", ".txt", ".model"}
        and p.name != "studio.json"
    }


def load_base(path: Path, device: str, tokenizer_path: Path | None = None):
    hf, _, _ = hf_modules()
    if not path.is_dir():
        raise FileNotFoundError(path)
    if not list(path.glob("*.safetensors")):
        raise ValueError("expected local safetensors base")
    tok = hf.AutoTokenizer.from_pretrained(tokenizer_path or path, **LOCAL)
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError("missing chat template or EOS")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = hf.AutoModelForCausalLM.from_pretrained(
        path,
        **LOCAL,
        use_safetensors=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    return tok, model.to(device)


def chat_ids(tok, messages: list[dict], generation: bool) -> list[int]:
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError("missing chat template or EOS")
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation
    )
    return tok.encode(text, add_special_tokens=False)


def encode_hf_chat(tok, messages: list[dict], length: int) -> Batch:
    if not isinstance(messages, list) or not messages:
        raise ValueError("expected messages")
    for msg in messages:
        if (
            not isinstance(msg, dict)
            or msg.get("role") not in ("assistant", "system", "user")
            or not isinstance(msg.get("content"), str)
            or not msg["content"].strip()
            or any(t in msg["content"] for t in tok.all_special_tokens)
        ):
            raise ValueError("invalid chat message")
    ids = chat_ids(tok, messages, False)
    if len(ids) > length:
        raise ValueError("chat exceeds maximum length")
    labels = [-100] * len(ids)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        if not i:
            raise ValueError("missing prompt")
        prefix = chat_ids(tok, messages[:i], True)
        body = tok.encode(msg["content"], add_special_tokens=False)
        end = len(prefix) + len(body) + 1
        target = [*body, tok.eos_token_id]
        if not prefix or not body or ids[:end] != prefix + target:
            raise ValueError("assistant token boundary mismatch")
        labels[len(prefix) : end] = target
    if not any(label != -100 for label in labels[1:]):
        raise ValueError("no supervised tokens")
    return torch.tensor(ids), torch.tensor(labels)


def collate(rows: list[Batch], pad: int, device: str) -> dict:
    ids, labels = zip(*rows)
    x = pad_sequence(ids, batch_first=True, padding_value=pad)
    mask = torch.arange(x.size(1)) < torch.tensor([len(row) for row in ids])[:, None]
    return {
        "input_ids": x.to(device),
        "attention_mask": mask.long().to(device),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100).to(device),
    }


def publish(model, tok, path: Path, metadata: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)
        model.save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        files = snapshot_id(stage)
        if not {"adapter_model.safetensors", "adapter_config.json"} <= files.keys():
            raise ValueError("incomplete adapter")
        _, _, load_file = hf_modules()
        weights = load_file(stage / "adapter_model.safetensors")
        if not weights or any(not t.isfinite().all() for t in weights.values()):
            raise ValueError("invalid adapter weights")
        (stage / "studio.json").write_text(json.dumps(metadata | {"files": files}))
        stage.rename(path)


def hf_sft(
    cfg: HFSFTConfig, stop: Event | None = None, device: str | None = None
) -> None:
    _, peft, _ = hf_modules()
    device = device or device_name()
    path = RUNS / cfg.run_id / "adapter"
    if any(
        (path.parent / name).exists()
        for name in ("adapter", "latest.pt", "best.pt", "adapter.pt")
    ):
        raise ValueError("run exists")
    if stop and stop.is_set():
        return
    torch.manual_seed(cfg.seed)
    base = cfg.model.resolve()
    metadata = {"base": str(base), "identity": snapshot_id(base)}
    tok, model = load_base(base, device)
    rows = []
    length = min(cfg.max_length, model.config.max_position_embeddings)
    for n, row in json_lines(cfg.dataset):
        try:
            rows.append(encode_hf_chat(tok, row.get("messages"), length))
        except ValueError as exc:
            raise ValueError(f"{cfg.dataset} line {n}: {exc}") from exc
    train, val = split_rows(rows)
    for target in cfg.targets:
        layers = [
            layer
            for name, layer in model.named_modules()
            if name == target or name.endswith("." + target)
        ]
        if not layers or any(
            not isinstance(m, nn.Linear) or cfg.rank > min(m.weight.shape)
            for m in layers
        ):
            raise ValueError(f"invalid HF target or rank: {target}")
    adapter = peft.get_peft_model(
        model,
        peft.LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg.rank,
            lora_alpha=cfg.alpha,
            lora_dropout=cfg.dropout,
            target_modules=list(cfg.targets),
        ),
    )
    network = torch.compile(adapter) if cfg.compile else adapter
    params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr)
    path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    with (path.parent / "metrics.jsonl").open("w") as log:
        for step in range(1, cfg.max_steps + 1):
            if stop and stop.is_set():
                break
            begin = time.perf_counter()
            network.train()
            lr = lr_at(step, cfg.lr, cfg.warmup, cfg.max_steps)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            total = tokens = 0
            for _ in range(cfg.grad_accum):
                selected = [
                    train[i]
                    for i in torch.randint(len(train), (cfg.batch_size,)).tolist()
                ]
                batch = collate(selected, tok.pad_token_id, device)
                loss = network(**batch, use_cache=False).loss
                backward(loss, cfg.grad_accum)
                total += loss.item() / cfg.grad_accum
                tokens += batch["attention_mask"].sum().item()
            update(adapter, optimizer, cfg.grad_clip)
            completed = step
            row = {
                "step": step,
                "lr": lr,
                "loss": total,
                "tokens_per_second": tokens / (time.perf_counter() - begin),
                "trainable_params": sum(p.numel() for p in params),
                "vram": torch.cuda.memory_allocated() if device == "cuda" else 0,
            }
            if (
                step % cfg.eval_interval == 0
                or step == cfg.max_steps
                or (stop and stop.is_set())
            ):
                network.eval()
                with torch.no_grad():
                    row["val_loss"] = sum(
                        network(
                            **collate([pair], tok.pad_token_id, device), use_cache=False
                        ).loss.item()
                        for pair in val
                    ) / len(val)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
    if completed:
        publish(adapter, tok, path, metadata)
