from collections.abc import Generator

import torch
from tokenizers import Tokenizer
from torch import Tensor

from .config import ChatMessage, GenerateConfig
from .model import Cache, Transformer
from .tokenizer import ASSISTANT, BOS, EOS, SPECIAL, USER


def prompt_ids(tok: Tokenizer, text: str, chat: bool = False) -> list[int]:
    ids = tok.encode(text).ids
    return [BOS, USER, *ids, ASSISTANT] if chat else [BOS, *ids]


def chat_prompt_ids(
    tok: Tokenizer, messages: list[ChatMessage], max_ids: int, *, reserve: int = 0
) -> list[int]:
    latest = prompt_ids(tok, messages[-1].content, True)
    if len(latest) > max_ids:
        raise ValueError("prompt exceeds context_len")
    remaining = max_ids - reserve - len(latest)
    pairs = []
    for i in range(len(messages) - 3, -1, -2):
        user = tok.encode(messages[i].content).ids
        answer = tok.encode(messages[i + 1].content).ids
        pair = [USER, *user, ASSISTANT, *answer, EOS]
        if len(pair) > remaining:
            break
        pairs.append(pair)
        remaining -= len(pair)
    ids = [BOS]
    for pair in reversed(pairs):
        ids.extend(pair)
    ids.extend(latest[1:])
    return ids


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
        remove = probs.cumsum(0) - probs >= cfg.top_p
        remove[0] = False
        probs = probs.masked_fill(remove, 0)
        probs /= probs.sum()
    choice = int(indices[torch.multinomial(probs, 1)])
    candidates = [
        {"id": i, "probability": p}
        for i, p in zip(indices[:10].tolist(), probs[:10].tolist())
    ]
    return choice, candidates


def generate_ids(
    model: Transformer,
    prompt: list[int],
    cfg: GenerateConfig,
    *,
    greedy: bool = False,
    check_finite: bool = False,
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
            if check_finite and not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits")
            token, top = (
                (int(logits.argmax()), []) if greedy else sample(logits, history, cfg)
            )
        yield token, top
        if token == EOS:
            break
        history.append(token)


def hf_export_ids(model, prompt: list[int], cfg: GenerateConfig):
    history = prompt.copy()
    cache = None
    for _ in range(cfg.max_tokens):
        with torch.inference_mode():
            ids = torch.tensor(
                [history if cache is None else history[-1:]], device=model.device
            )
            output = model(ids, cache=cache, use_cache=True, logits_to_keep=1)
            cache = output.cache
            token, top = sample(output.logits[0, -1], history, cfg)
        yield token, top
        if token == EOS:
            break
        history.append(token)


def generate(
    model: torch.nn.Module,
    tok: Tokenizer,
    prompt: list[int],
    cfg: GenerateConfig,
    *,
    hf: bool = False,
) -> Generator[dict, None, None]:
    pending: list[int] = []
    samples = hf_export_ids if hf else generate_ids
    for token, top in samples(model, prompt, cfg):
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
