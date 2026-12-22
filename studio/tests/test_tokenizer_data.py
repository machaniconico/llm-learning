from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from small_llm.config import DATA
from small_llm.data import Batches, build_data, prepare, read_split, write_split
from small_llm.tokenizer import (
    SPECIAL,
    fingerprint,
    inspect_text,
    load_tokenizer,
    train_tokenizer,
)


def test_tokenizer_roundtrip_and_special_ids(tmp_path: Path) -> None:
    tok = train_tokenizer(["日本語 hello", "hello こんにちは"], 300)
    path = tmp_path / "tok.json"
    tok.save(str(path))
    for t in (tok, load_tokenizer(path)):
        for text in ("  未見𠮷🙂e\u0301\n hello  ", ""):
            assert t.decode(t.encode(text).ids) == text
            assert inspect_text(t, text)["bytes"] == list(text.encode())
        assert [t.encode(s).ids for s in SPECIAL] == [[i] for i in range(6)]
        assert inspect_text(t, "")["compression"] == 0


@pytest.mark.parametrize("high,dtype", [(65535, np.uint16), (65536, np.uint32)])
def test_memmap_dtype_and_integrity(tmp_path: Path, high: int, dtype: type) -> None:
    path = tmp_path / "x.bin"
    write_split(path, [[1, high]])
    ids = read_split(path, 1)
    assert ids.dtype == dtype and ids.tolist() == [1, high]
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="byte length"):
        read_split(path, 1)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_split(path, 1)


@pytest.mark.parametrize("n", [0, 4, 5, 6])
def test_batch_shift_and_short_split(corpus: Tokenizer, n: int) -> None:
    write_split(DATA / "val.bin", [list(range(n))], fingerprint(corpus))
    if n <= 4:
        with pytest.raises(ValueError, match="val.bin.*5 tokens"):
            Batches("val", 4, corpus)
    else:
        torch.manual_seed(7)
        x, y = Batches("val", 4, corpus)(64)
        assert torch.equal(x + 1, y)
        assert x[:, 0].min() == 0 and y[:, -1].max() == n - 1


def test_custom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "input"
    src.mkdir()
    (src / "a.txt").write_text("a日本語" * 200)
    (src / "b.jsonl").write_text('{"text":"hello"}\n')
    prepare("custom", source=src)
    tok = build_data(262)
    for split in ("train", "val"):
        assert Batches(split, 10, tok)(2)[0].shape == (2, 10)
