import json

import pytest
import torch
from fastapi.testclient import TestClient

from small_llm import server
from small_llm.config import ModelConfig, TrainConfig
from small_llm.model import Transformer, inspect_attention
from small_llm.tokenizer import TOKENIZER, trace_bpe_merges, train_tokenizer
from small_llm.train_pretrain import pretrain


@torch.no_grad()
def test_causal_gqa():
    model = Transformer(ModelConfig(d_model=32, n_heads=4, n_kv_heads=2, n_layers=2))
    ids = torch.arange(64)[None]
    logits = model(ids)
    weights = inspect_attention(model, ids)
    assert weights.shape == (2, 4, 64, 64)
    assert not weights.triu(1).any()
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4, 64))
    # Compare each head's weighted values with the real SDPA path in both blocks.
    x = model.embed(ids)
    for layer, block in enumerate(model.blocks):
        args = (model.cos[:64], model.sin[:64])
        delta, (_, v) = block.attn(block.before_attn(x), *args, None)
        out = weights[layer] @ v.repeat_interleave(2, dim=1)
        torch.testing.assert_close(
            block.attn.out(out.transpose(1, 2).reshape_as(x)), delta
        )
        x, _ = block(x, *args, None)
    torch.testing.assert_close(model(ids), logits)
    assert inspect_attention(model, ids[0, :1]).eq(1).all()
    for bad in (torch.arange(0), torch.arange(65), ids.expand(2, -1)):
        with pytest.raises(ValueError):
            inspect_attention(model, bad)


@pytest.mark.parametrize(
    "text", ["", "ababab ab", "日本語 日本語！", "abc<|user|>日本", "aaaaa"]
)
def test_trace(tmp_path, text):
    path = tmp_path / "tokenizer.json"
    tok = train_tokenizer(["ababab ab " * 8, "日本語 日本語！", "aaaaa", "abc"], 320)
    tok.save(str(path))
    steps = trace_bpe_merges(path, text)
    assert steps[-1]["tokens"] == tok.encode(text).tokens
    assert steps[0]["pair"] is None
    if "<|" not in text:
        assert steps[0]["count"] == len(text.encode())
    rules = json.loads(path.read_text())["model"]["merges"]
    ranks = []
    for i, item in enumerate(steps[1:], 1):
        assert item["step"] == i
        assert item["count"] == len(item["tokens"]) < steps[i - 1]["count"]
        assert item["merged"] == "".join(item["pair"])
        ranks.append(rules.index(item["pair"]))
    assert ranks == sorted(ranks)
    if text.startswith("abab"):
        assert steps[1]["pair"] == ["a", "b"]
        assert steps[1]["tokens"][:3] == ["ab"] * 3
    if not text:
        assert len(steps) == 1


client = TestClient(server.app)
ATTENTION = "/api/inspect/attention"
MERGES = "/api/tokenizer/merges"
BODY = {"run_id": "pretrain", "which": "latest", "text": "日本"}


def test_missing_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert client.post(ATTENTION, json=BODY).status_code == 404
    assert not server.gpu.locked()
    for change in (
        {"run_id": "../x"},
        {"which": "adapter"},
        {"text": ""},
        {"max_tokens": 0},
        {"max_tokens": 65},
    ):
        assert client.post(ATTENTION, json=BODY | change).status_code == 422
    assert client.post(MERGES, json={"text": ""}).status_code == 404
    assert client.post(MERGES, json={"text": "日" * 257}).status_code == 422


def test_visualizations_lock(corpus, monkeypatch):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    monkeypatch.setattr(server, "device_name", lambda: "cpu")
    with server.gpu:
        assert client.post(ATTENTION, json=BODY).status_code == 409
        response = client.post(MERGES, json={"text": "日本"})
        assert response.status_code == 200
        assert response.json()["steps"] == trace_bpe_merges(TOKENIZER, "日本")
        assert server.gpu.locked()
    default = client.post(ATTENTION, json=BODY | {"text": "a" * 50})
    assert default.status_code == 200
    assert len(default.json()["tokens"]) == 32
    assert not server.gpu.locked()
    response = client.post(ATTENTION, json=BODY | {"which": "best", "max_tokens": 3})
    assert response.status_code == 200
    data = response.json()
    assert data["tokens"] == corpus.encode("日本").tokens[:3]
    assert torch.tensor(data["weights"]).shape == (
        data["n_layers"],
        data["n_heads"],
        3,
        3,
    )
    assert not server.gpu.locked()

    def reject(*args):
        assert server.gpu.locked()
        raise ValueError("bad checkpoint")

    monkeypatch.setattr(server, "load_model", reject)
    assert client.post(ATTENTION, json=BODY).status_code == 422
    assert not server.gpu.locked()


def test_trace_caps_long_history(tmp_path):
    text = "".join(chr(0x4E00 + i) for i in range(256))
    path = tmp_path / "tokenizer.json"
    train_tokenizer([text], 1200).save(str(path))
    steps = trace_bpe_merges(path, text)
    assert len(steps) == 120
    assert steps[-1]["truncated"]
    assert steps[0]["count"] == 768
