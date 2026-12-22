import json
from collections.abc import Iterator
from pathlib import Path

import torch

from .config import RUNS, HFGenerateConfig
from .generate import sample
from .model import device_name
from .train_hf import chat_ids, hf_modules, load_base, snapshot_id


def load_hf_adapter(cfg: HFGenerateConfig, device: str):
    _, peft, _ = hf_modules()
    path = RUNS / cfg.run_id / "adapter"
    metadata = json.loads((path / "studio.json").read_text())
    base = Path(metadata["base"])
    if snapshot_id(base) != metadata["identity"]:
        raise ValueError("HF base mismatch")
    if snapshot_id(path) != metadata["files"]:
        raise ValueError("invalid HF adapter")
    tok, model = load_base(base, device, path)
    model = peft.PeftModel.from_pretrained(
        model, str(path), local_files_only=True, trust_remote_code=False
    )
    return tok, model.to(device).eval()


def stream_hf(model, tok, prompt: str, cfg: HFGenerateConfig) -> Iterator[dict]:
    history = chat_ids(tok, [{"role": "user", "content": prompt}], True)
    remaining = model.config.max_position_embeddings - len(history)
    if remaining < 0:
        raise ValueError("prompt exceeds context length")
    cache = None
    pending = []
    for _ in range(min(remaining, cfg.max_tokens)):
        with torch.inference_mode():
            ids = torch.tensor(
                [history if cache is None else history[-1:]], device=model.device
            )
            output = model(input_ids=ids, cache=cache, use_cache=True)
            cache = output.cache
            token, _ = sample(output.logits[0, -1], history, cfg)
        if token == tok.eos_token_id:
            break
        history.append(token)
        pending.append(token)
        text = tok.decode(
            pending, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if text.endswith("\ufffd"):
            text = ""
        else:
            pending.clear()
        yield {"id": token, "text": text, "top": []}
    if pending:
        yield {
            "id": None,
            "text": tok.decode(pending, skip_special_tokens=True),
            "top": [],
        }


def hf_generate(
    prompt: str, cfg: HFGenerateConfig, device: str | None = None
) -> Iterator[dict]:
    tok, model = load_hf_adapter(cfg, device or device_name())
    yield from stream_hf(model, tok, prompt, cfg)
