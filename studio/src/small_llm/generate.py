from collections.abc import Generator

import torch
from tokenizers import Tokenizer
from torch import Tensor

from .config import GenerateConfig
from .model import Cache, Transformer
from .tokenizer import ASSISTANT, BOS, EOS, SPECIAL, USER


def prompt_ids(tok: Tokenizer, text: str, chat: bool = False) -> list[int]:
    ids = tok.encode(text).ids
    return [BOS, USER, *ids, ASSISTANT] if chat else [BOS, *ids]


def sample(
    logits: Tensor, history: list[int], cfg: GenerateConfig
) -> tuple[int, list[dict]]:
    scores = logits.float().clone()
    if cfg.repetition_penalty != 1:
        seen = list(set(history))
        repeated = scores[seen]
        scores[seen] = torch.where(
            repeated < 0,
            repeated * cfg.repetition_penalty,
            repeated / cfg.repetition_penalty,
        )
    scores = (scores - scores.max()) / cfg.temperature
    if cfg.top_k:
        values, indices = scores.topk(min(max(10, cfg.top_k), len(scores)))
        values[cfg.top_k :] = -torch.inf
    else:
        values, indices = scores.sort(descending=True)
    probs = values.softmax(0)
    if cfg.top_p < 1:
        probs = probs.masked_fill(probs.cumsum(0) - probs >= cfg.top_p, 0)
        probs /= probs.sum()
    choice = int(indices[torch.multinomial(probs, 1)])
    candidates = [
        {"id": i, "probability": p}
        for i, p in zip(indices[:10].tolist(), probs[:10].tolist())
    ]
    return choice, candidates


def generate_ids(
    model: Transformer, prompt: list[int], cfg: GenerateConfig, *, greedy: bool = False
) -> Generator[tuple[int, list[dict]], None, None]:
    """Yield raw samples including the terminating EOS for policy scoring."""
    device = model.embed.weight.device
    history = prompt.copy() or [BOS]
    remaining = model.config.context_len - len(history)
    if remaining < 0:
        raise ValueError("prompt exceeds context_len")
    cache: Cache = []
    model.eval()
    for _ in range(min(cfg.max_tokens, remaining)):
        # Leave inference mode before yielding across an async/thread boundary.
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            ids = torch.tensor([history if not cache else history[-1:]], device=device)
            logits = model(ids, cache)[0, -1]
            token, top = (
                (int(logits.argmax()), []) if greedy else sample(logits, history, cfg)
            )
        yield token, top
        if token == EOS:
            break
        history.append(token)


def generate(
    model: Transformer, tok: Tokenizer, prompt: list[int], cfg: GenerateConfig
) -> Generator[dict, None, None]:
    pending: list[int] = []
    for token, top in generate_ids(model, prompt, cfg):
        if token == EOS:
            break
        if token >= len(SPECIAL):
            pending.append(token)
        text = tok.decode(pending)
        if text.endswith("\ufffd"):
            text = ""
        else:
            pending.clear()
        for item in top:
            item["token"] = tok.id_to_token(item["id"])
        yield {"id": token, "text": text, "top": top}
    if pending:
        yield {"id": None, "text": tok.decode(pending), "top": []}
