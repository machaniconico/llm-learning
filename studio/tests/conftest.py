from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from small_llm.config import DATA, PRESETS, ModelConfig
from small_llm.data import prepare, write_split
from small_llm.tokenizer import TOKENIZER, fingerprint, train_tokenizer


@pytest.fixture(scope="session", autouse=True)
def cpu_threads() -> Iterator[None]:
    old = torch.get_num_threads()
    torch.set_num_threads(min(old, 4))
    yield
    torch.set_num_threads(old)


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tokenizer:
    monkeypatch.chdir(tmp_path)
    prepare("sft-demo")
    tok = train_tokenizer(["abc hello 日本語"], 262)
    tok.save(str(TOKENIZER))
    for split in ("train", "val"):
        write_split(
            DATA / f"{split}.bin", [tok.encode("abc" * 128).ids], fingerprint(tok)
        )
    monkeypatch.setitem(
        PRESETS,
        "nano",
        ModelConfig(d_model=32, n_heads=2, n_kv_heads=1, n_layers=1, context_len=32),
    )
    return tok
