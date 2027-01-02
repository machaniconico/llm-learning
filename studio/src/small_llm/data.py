import json
from collections.abc import Iterable, Iterator
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import torch
from tokenizers import Tokenizer

from .config import DATA
from .generate import prompt_ids
from .tokenizer import BOS, EOS, SPECIAL, TOKENIZER, fingerprint, train_tokenizer

Batch = tuple[torch.Tensor, torch.Tensor]
DEMO = [
    ("こんにちは", "こんにちは！"),
    ("日本の首都は？", "東京です。"),
    ("Hello", "Hi!"),
    ("Two plus two?", "Four."),
]


class JsonLineError(ValueError):
    def __init__(self, path: Path, line: int, cause: Exception):
        super().__init__(f"{path} line {line}: {cause}")
        self.line = line


def _reject_constant(value: str):
    raise ValueError("invalid JSON constant")


def _unique_object(pairs: list) -> dict:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON key")
    return row


def strict_json(text: str):
    return json.loads(
        text, parse_constant=_reject_constant, object_pairs_hook=_unique_object
    )


def json_lines(
    path: Path, stream: Iterable[bytes] | None = None, *, strict: bool = False
) -> Iterator[tuple[int, dict]]:
    if stream is None:
        with path.open("rb") as f:
            yield from json_lines(path, f, strict=strict)
        return
    for line_no, line in enumerate(stream, 1):
        try:
            text = line.decode("utf-8")
            row = strict_json(text) if strict else json.loads(text)
            if type(row) is not dict:
                raise ValueError("expected object")
        except (ValueError, RecursionError) as exc:
            raise JsonLineError(path, line_no, exc) from exc
        yield line_no, row


def documents(name: str, source: Path | None) -> Iterator[str]:
    if name == "custom":
        if source is None or not source.is_dir():
            raise ValueError("custom requires a source directory")
        for path in sorted(source.rglob("*")):
            if path.suffix == ".txt":
                yield path.read_text(encoding="utf-8")
            elif path.suffix == ".jsonl":
                for n, row in json_lines(path):
                    if type(row.get("text")) is not str:
                        raise ValueError(f"{path} line {n}: expected text")
                    yield row["text"]
    elif name == "bilingual-mix":
        yield from chain.from_iterable(
            zip(documents("tinystories-en", None), documents("wiki-ja", None))
        )
    else:
        from datasets import load_dataset

        sources = {
            "tinystories-en": ("roneneldan/TinyStories",),
            "wiki-ja": ("wikimedia/wikipedia", "20231101.ja"),
        }
        if name not in sources:
            raise ValueError(f"unknown dataset {name}")
        for row in load_dataset(*sources[name], split="train", streaming=True):
            yield row["text"]


def prepare(
    name: str,
    max_docs: int = 5000,
    max_bytes: int = 100_000_000,
    source: Path | None = None,
) -> Path:
    DATA.mkdir(exist_ok=True)
    if name in {"dpo-demo", "grpo-demo"}:
        path = DATA / f"{name}.jsonl"
        if name == "dpo-demo":
            rows = [
                {"prompt": q, "chosen": a, "rejected": b}
                for q, a, b in [
                    ("日本の首都？", "東京", "大阪"),
                    ("一足す一", "二", "三"),
                    ("Two plus two?", "Four.", "Five."),
                    ("Sky color?", "Blue", "Green"),
                ]
            ]
        else:
            rows = [
                {"prompt": q, "answer": a}
                for q, a in [
                    ("2 + 2 =", "4"),
                    ("3 - 1 =", "2"),
                    ("5 + 3 =", "8"),
                    ("4 * 3 =", "12"),
                ]
            ]
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
        return path
    if name == "sft-demo":
        path = DATA / "sft-demo.jsonl"
        with path.open("w") as f:
            for q, a in DEMO:
                print(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": q},
                                {"role": "assistant", "content": a},
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    file=f,
                )
        return path
    if max_docs < 1 or max_bytes < 1:
        raise ValueError("limits must be positive")
    path = DATA / "corpus.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for text in islice(documents(name, source), max_docs):
            raw = text.encode()
            part = raw[:max_bytes].decode(errors="ignore")
            if part.strip():
                print(json.dumps({"text": part}, ensure_ascii=False), file=f)
            max_bytes -= len(raw)
            if max_bytes <= 0:
                break
        if not f.tell():
            raise ValueError("empty corpus")
    tmp.replace(path)
    return path


def write_split(path: Path, chunks: Iterable[list[int]], identity: str = "") -> None:
    """Stage as uint32 so even one-shot iterators need bounded RAM."""
    high = count = 0
    with TemporaryFile(dir=path.parent) as scratch:
        for chunk in chunks:
            if not chunk:
                continue
            high = max(high, max(chunk))
            if min(chunk) < 0 or high > 2**32 - 1:
                raise ValueError("invalid token id")
            np.asarray(chunk, dtype=np.uint32).tofile(scratch)
            count += len(chunk)
        dtype = "uint16" if high <= 65535 else "uint32"
        scratch.seek(0)
        with path.open("wb") as out:
            while block := scratch.read(4 * 1024**2):
                np.frombuffer(block, np.uint32).astype(dtype, copy=False).tofile(out)
    path.with_suffix(".json").write_text(
        json.dumps({"dtype": dtype, "count": count, "tokenizer": identity})
    )


def read_split(path: Path, length: int, identity: str = "") -> np.memmap:
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["dtype"] not in ("uint16", "uint32") or meta["tokenizer"] != identity:
        raise ValueError(f"{path}: dtype or tokenizer mismatch")
    dtype = np.dtype(meta["dtype"])
    if path.stat().st_size != meta["count"] * dtype.itemsize:
        raise ValueError(f"{path}: invalid byte length")
    if meta["count"] <= length:
        raise ValueError(f"{path}: split needs at least {length + 1} tokens")
    return np.memmap(path, mode="r", dtype=dtype)


def document_ids(tok: Tokenizer, text: str) -> list[int]:
    return [BOS, *tok.encode(text).ids, EOS]


def build_data(vocab_size: int = 8192) -> Tokenizer:
    corpus = DATA / "corpus.jsonl"

    def texts(validation: bool) -> Iterator[str]:
        for n, row in json_lines(corpus):
            text = row["text"]
            # Split the first document too, for single-file corpora.
            if n == 1:
                cut = max(1, len(text) // 10)
                yield text[:cut] if validation else text[cut:]
            elif (n % 10 == 0) == validation:
                yield text

    tok = train_tokenizer(texts(False), vocab_size)
    tok.save(str(TOKENIZER))
    for split in ("train", "val"):
        chunks = (document_ids(tok, t) for t in texts(split == "val") if t)
        write_split(DATA / f"{split}.bin", chunks, fingerprint(tok))
    return tok


class Batches:
    def __init__(self, split: str, length: int, tok: Tokenizer) -> None:
        self.length = length
        self.ids = read_split(DATA / f"{split}.bin", length, fingerprint(tok))

    def __call__(self, size: int) -> Batch:
        starts = torch.randint(len(self.ids) - self.length, (size, 1)).numpy()
        windows = self.ids[starts + np.arange(self.length + 1)]
        tokens = torch.from_numpy(windows.astype(np.int64))
        return tokens[:, :-1], tokens[:, 1:]


MIN_SPLIT_ROWS = 2


def split_rows[T](rows: list[T]) -> tuple[list[T], list[T]]:
    if len(rows) < MIN_SPLIT_ROWS:
        raise ValueError("need at least two valid rows")
    cut = max(1, len(rows) // 10)
    return rows[cut:], rows[:cut]


def checked_text(row: dict, key: str) -> str:
    value = row.get(key)
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(s in value for s in SPECIAL)
    ):
        raise ValueError(
            f"invalid {key}: expected nonempty text without reserved markers"
        )
    value.encode("utf-8")
    return value


def dpo_fits(targets: list[int] | torch.Tensor, length: int) -> bool:
    """Check one extra shifted target. Missing padding is implicitly masked."""
    return (len(targets) <= length or int(targets[length]) == -100) and (
        EOS in targets[: length + 1]
    )


def dpo_pairs(path: Path, tok: Tokenizer, length: int) -> list[tuple[Batch, Batch]]:
    from .train_sft import encode_chat

    pairs = []
    for n, row in json_lines(path):
        try:
            user = {"role": "user", "content": checked_text(row, "prompt")}
            answers = []
            for key in ("chosen", "rejected"):
                msg = {"role": "assistant", "content": checked_text(row, key)}
                x, y = encode_chat(tok, [user, msg], length + 1)
                if not dpo_fits(y, length):
                    raise ValueError("answer exceeds context_len")
                answers.append((x[:-1], y[:-1]))
            chosen, rejected = answers
            if torch.equal(chosen[1], rejected[1]):
                raise ValueError("identical tokenized answers")
            pairs.append((chosen, rejected))
        except ValueError as exc:
            raise ValueError(f"{path} line {n}: {exc}") from exc
    return pairs


Problem = tuple[list[int], str]


def grpo_fits(prompt_tokens: int, length: int, max_new_tokens: int) -> bool:
    return prompt_tokens + max_new_tokens <= length


def grpo_problems(
    path: Path, tok: Tokenizer, length: int, max_new_tokens: int
) -> list[Problem]:
    rows = []
    for n, row in json_lines(path):
        try:
            prompt = prompt_ids(tok, checked_text(row, "prompt"), chat=True)
            if not grpo_fits(len(prompt), length, max_new_tokens):
                raise ValueError("prompt plus generation exceeds context_len")
            rows.append((prompt, checked_text(row, "answer")))
        except ValueError as exc:
            raise ValueError(f"{path} line {n}: {exc}") from exc
    return rows
