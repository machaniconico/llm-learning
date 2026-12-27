import json
from pathlib import Path

import pytest
import test_hf
from fastapi.testclient import TestClient

from small_llm import server
from small_llm.config import ChatMessage, TrainConfig
from small_llm.generate import chat_prompt_ids
from small_llm.hf_generate import hf_chat_prompt_ids
from small_llm.tokenizer import ASSISTANT, BOS, EOS, USER
from small_llm.train_pretrain import pretrain

tiny_model = test_hf.tiny
client = TestClient(server.app)
STREAM = "/api/generate/stream"
EXPORT = "/api/export/generate/stream"
HF = "/api/hf/generate/stream"
Q = {"role": "user", "content": "a"}
A = {"role": "assistant", "content": "b"}


def test_chat_prompt_ids(corpus):
    messages = [ChatMessage(**m) for m in [Q, A, Q, A, Q]]
    a, b = (corpus.encode(x).ids for x in ("a", "b"))
    pair = [USER, *a, ASSISTANT, *b, EOS]
    last = [USER, *a, ASSISTANT]
    for n in range(3):
        expected = [BOS, *(pair * n), *last]
        assert chat_prompt_ids(corpus, messages, len(expected)) == expected
    with pytest.raises(ValueError, match="prompt exceeds context_len"):
        chat_prompt_ids(corpus, messages, len(last))


def test_hf_trims_whole_turns():
    class Template:
        chat_template = "test"
        eos_token_id = 0

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            return "".join(m["content"] for m in messages) + "!"

        def encode(self, text, add_special_tokens):
            return list(text.encode())

    messages = [ChatMessage(**m) for m in [Q, A, Q]]
    assert hf_chat_prompt_ids(Template(), messages, 4) == list(b"aba!")
    assert hf_chat_prompt_ids(Template(), messages, 3) == list(b"a!")
    with pytest.raises(ValueError, match="prompt exceeds"):
        hf_chat_prompt_ids(Template(), messages, 1)


@pytest.mark.parametrize("url", [STREAM, EXPORT, HF])
def test_invalid_messages(url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    body = {"prompt": "a", "chat": True}
    if url == EXPORT:
        body["export_name"] = "a"
    for messages in (
        [],
        [A, Q],
        [Q, Q],
        [Q, A],
        [Q | {"content": "  "}],
        [Q | {"content": ""}, A | {"content": "  "}, Q],
        [Q | {"content": ""}, A, Q],
        [Q, A | {"content": "  "}, Q],
        [Q, A | {"content": "\ud800"}, Q],
        [Q, A] * 32 + [Q],
        [Q | {"role": "system"}],
    ):
        response = client.post(
            url,
            content=json.dumps(body | {"messages": messages}),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422
    assert (
        client.post(url, json=body | {"messages": [Q], "chat": False}).status_code
        == 422
    )


def test_chat_streams(corpus, monkeypatch):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    export = {
        "run_id": "pretrain",
        "format": "checkpoint",
        "precision": "int8",
        "export_name": "a",
    }
    assert client.post("/api/export", json=export).status_code == 201
    seen = []
    original = server.generate

    def capture(model, tok, ids, cfg, **kwargs):
        seen.append(ids)
        return original(model, tok, ids, cfg, **kwargs)

    monkeypatch.setattr(server, "generate", capture)
    messages = [Q | {"content": "a" * 40}, A, Q, A, Q]
    for url in (STREAM, EXPORT):
        body = {"chat": True, "prompt": "ignored", "max_tokens": 1}
        if url == EXPORT:
            body["export_name"] = "a"
        context_boundary = 29 if url == EXPORT else 30
        for length in (40, context_boundary):
            bad = [Q | {"content": "a" * length}]
            response = client.post(url, json=body | {"messages": bad})
            assert response.status_code == 422
            assert "prompt exceeds context_len" in response.text
            assert not server.gpu.locked()
        response = client.post(url, json=body | {"messages": messages})
        assert response.status_code == 200 and "event: done" in response.text
        assert seen[-1] == chat_prompt_ids(
            corpus, [ChatMessage(**m) for m in messages[2:]], 32
        )
        assert not server.gpu.locked()

    history = [Q, A] * 6 + [Q]
    body = {"chat": True, "messages": history, "max_tokens": 16}
    response = client.post(STREAM, json=body)
    assert response.status_code == 200 and "event: done" in response.text
    assert len(seen[-1]) <= 16
    assert seen[-1] == chat_prompt_ids(corpus, [ChatMessage(**m) for m in history], 16)

    # A latest turn that fills the context is accepted even with a large request.
    latest = Q | {"content": "a" * 29}
    body.update(messages=[Q, A, latest], max_tokens=128)
    response = client.post(STREAM, json=body)
    assert response.status_code == 200 and "event: done" in response.text
    assert len(seen[-1]) == 32
    assert "event: token" not in response.text
    response = client.post(EXPORT, json=body | {"export_name": "a"})
    assert response.status_code == 422
    assert not server.gpu.locked()


def test_hf_chat_stream(tiny_model, monkeypatch):
    tok, cfg = tiny_model
    base = Path("data/hf-models/tiny")
    base.parent.mkdir(parents=True)
    cfg.model.rename(base)
    server.hf_sft(cfg.model_copy(update={"model": base}), device="cpu")
    monkeypatch.setattr(server, "device_name", lambda: "cpu")
    long_question = Q | {"content": "a" * 100}
    body = {"messages": [long_question, A, Q, A, Q], "max_tokens": 1}
    response = client.post(HF, json=body)
    assert response.status_code == 200 and "event: done" in response.text
    body.update(messages=[Q, A, long_question], max_tokens=0)
    assert client.post(HF, json=body).status_code == 422

    seen = []
    stream_hf = server.stream_hf

    def capture(model, tok, prompt, cfg, ids):
        seen.append(ids)
        return stream_hf(model, tok, prompt, cfg, ids)

    monkeypatch.setattr(server, "stream_hf", capture)
    history = [Q, A] * 6 + [Q]
    messages = [ChatMessage(**m) for m in history]
    for max_tokens, limit in [(48, 16), (64, 4)]:
        response = client.post(HF, json={"messages": history, "max_tokens": max_tokens})
        assert response.status_code == 200 and "event: done" in response.text
        assert len(seen[-1]) <= limit
        assert seen[-1] == hf_chat_prompt_ids(tok, messages, limit)
    assert not server.gpu.locked()
