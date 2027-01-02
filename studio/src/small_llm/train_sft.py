from pathlib import Path
from threading import Event

import torch
from tokenizers import Tokenizer

from .config import SFTConfig, preset_config
from .data import Batch, json_lines
from .model import device_name
from .tokenizer import ASSISTANT, BOS, EOS, PAD, SPECIAL, SYSTEM, USER, load_tokenizer
from .train_pretrain import Sampler, checkpoint, fit, load_model

ROLES = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}


def chat_tokens(tok: Tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    ids = [BOS]
    labels = [-100]
    for msg in messages:
        role = ROLES[msg["role"]]
        content = msg["content"]
        if not isinstance(content, str) or any(s in content for s in SPECIAL):
            raise ValueError("expected text without reserved markers")
        body = tok.encode(content).ids
        ids.extend([role, *body])
        labels.append(-100)
        if role == ASSISTANT:
            ids.append(EOS)
            labels.extend([*body, EOS])
        else:
            labels.extend([-100] * len(body))
    return ids, labels


def encode_chat(tok: Tokenizer, messages: list[dict], length: int) -> Batch:
    ids, labels = chat_tokens(tok, messages)
    # Each target describes the next token, including the final answer EOS.
    x = ids[:-1][:length]
    y = labels[1 : length + 1]
    return torch.tensor(x + [PAD] * (length - len(x))), torch.tensor(
        y + [-100] * (length - len(y))
    )


def examples(path: Path, tok: Tokenizer, length: int) -> list[Batch]:
    result = []
    for n, row in json_lines(path):
        try:
            pair = encode_chat(tok, row["messages"], length)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} line {n}: {exc}") from exc
        if (pair[1] != -100).any():
            result.append(pair)
    if not result:
        raise ValueError("no supervised examples")
    return result


def sft(cfg: SFTConfig, stop: Event | None = None, device: str | None = None) -> None:
    device = device or device_name()
    torch.manual_seed(cfg.seed)
    tok = load_tokenizer()
    expected = preset_config(cfg.preset, tok.get_vocab_size()) if cfg.preset else None
    model = load_model(checkpoint(cfg.source, cfg.source_which), tok, device, expected)
    if cfg.lora:
        from .lora import apply_lora

        apply_lora(model, cfg.lora)
    pairs = examples(cfg.dataset, tok, model.config.context_len)

    def sampler(rows: list[Batch]) -> Sampler:
        def batch(size: int) -> Batch:
            chosen = [rows[i] for i in torch.randint(len(rows), (size,)).tolist()]
            x, y = zip(*chosen)
            return torch.stack(x), torch.stack(y)

        return batch

    holdout = max(1, len(pairs) // 10)
    fit(
        cfg,
        model,
        tok,
        sampler(pairs[holdout:] or pairs),
        sampler(pairs[:holdout]),
        stop,
        device,
    )
