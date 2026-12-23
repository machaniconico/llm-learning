import json
import re
from collections.abc import Iterable
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import DATA

SPECIAL = [
    f"<|{name}|>" for name in ("pad", "bos", "eos", "system", "user", "assistant")
]
PAD, BOS, EOS, SYSTEM, USER, ASSISTANT = range(6)
TOKENIZER = DATA / "tokenizer.json"


def train_tokenizer(texts: Iterable[str], vocab_size: int = 8192) -> Tokenizer:
    if vocab_size < 256 + len(SPECIAL):
        raise ValueError("vocab_size must be >= 262")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        texts,
        trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return tok


def load_tokenizer(path: Path = TOKENIZER) -> Tokenizer:
    tok = Tokenizer.from_str(path.read_text())
    if [tok.token_to_id(s) for s in SPECIAL] != list(range(6)):
        raise ValueError("incompatible special tokens")
    return tok


def fingerprint(tok: Tokenizer) -> str:
    return sha256(tok.to_str().encode()).hexdigest()


def inspect_text(tok: Tokenizer | None, text: str) -> dict:
    if not text:
        return {
            "tokens": [],
            "ids": [],
            "bytes": [],
            "characters": 0,
            "compression": 0.0,
        }
    enc = (tok or load_tokenizer()).encode(text)
    return {
        "tokens": enc.tokens,
        "ids": enc.ids,
        "bytes": list(text.encode()),
        "characters": len(text),
        "compression": len(text) / len(enc.ids) if enc.ids else 0.0,
    }


def trace_bpe_merges(tok_path: Path, text: str) -> list[dict]:
    """Replay ranked, non-overlapping merges within ByteLevel word boundaries."""
    tok = load_tokenizer(tok_path)
    merges = json.loads(tok.to_str())["model"]["merges"]
    ranks = {
        tuple(rule.split(" ") if isinstance(rule, str) else rule): rank
        for rank, rule in enumerate(merges)
    }
    # Added tokens bypass the ByteLevel pre-tokenizer.
    words = []
    for chunk in re.split("(" + "|".join(map(re.escape, SPECIAL)) + ")", text):
        if chunk in SPECIAL:
            words.append([chunk])
        elif chunk:
            words.extend(
                list(word) for word, _ in tok.pre_tokenizer.pre_tokenize_str(chunk)
            )

    steps = []
    pair = None
    while True:
        tokens = [token for word in words for token in word]
        steps.append(
            {
                "step": len(steps),
                "pair": list(pair) if pair else None,
                "merged": "".join(pair) if pair else "",
                "tokens": tokens,
                "count": len(tokens),
            }
        )
        candidates = (p for word in words for p in pairwise(word) if p in ranks)
        pair = min(candidates, key=ranks.get, default=None)
        if pair is None:
            break
        if len(steps) >= 120:
            steps[-1]["truncated"] = True
            break
        for word in words:
            result = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                    result.append("".join(pair))
                    i += 2
                else:
                    result.append(word[i])
                    i += 1
            word[:] = result
    return steps
