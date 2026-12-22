import json

import pytest
import torch
from tokenizers import Tokenizer
from typer.testing import CliRunner

from small_llm.cli import app
from small_llm.config import RUNS, GenerateConfig, SFTConfig, TrainConfig
from small_llm.generate import generate
from small_llm.tokenizer import BOS
from small_llm.train_pretrain import checkpoint, load_model, pretrain, read_state
from small_llm.train_sft import sft


def diagnostic() -> dict:
    result = CliRunner().invoke(app, ["env"], env={"NO_COLOR": "1", "COLUMNS": "180"})
    assert result.exit_code == 0, result.exception
    return json.loads(result.stdout)


def test_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = diagnostic()
    assert not info["available"] and info["device"] == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_env_cuda_smoke(corpus: Tokenizer) -> None:
    info = diagnostic()
    assert info["bf16"] and info["sdpa"]
    if "5090" in info["gpu"]:
        assert info["arch"] == "sm_120" and info["cuda"] == "12.8"
    cfg = TrainConfig(max_steps=24, warmup=2, lr=0.005)
    pretrain(cfg)
    losses = [
        json.loads(line)["loss"]
        for line in (RUNS / "pretrain/metrics.jsonl").read_text().splitlines()
    ]
    assert sum(losses[-4:]) < sum(losses[:4])
    pretrain(cfg.model_copy(update={"max_steps": 26, "resume": True}))
    path = checkpoint("pretrain")
    assert read_state(path)["step"] == 26
    model = load_model(path, corpus, "cuda")
    assert list(generate(model, corpus, [BOS], GenerateConfig(max_tokens=4, top_k=1)))
    sft(SFTConfig(max_steps=5))
    assert read_state(checkpoint("sft"))["step"] == 5
