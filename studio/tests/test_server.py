import asyncio
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer

from small_llm import server
from small_llm.config import TrainConfig
from small_llm.train_pretrain import checkpoint, pretrain

client = TestClient(server.app)


def test_web_empty_state_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert client.get("/").status_code == 200
    assert client.get("/api/env").status_code == 200
    for key in ("runs", "checkpoints"):
        response = client.get("/api/" + key)
        assert response.status_code == 200 and response.json() == []
    for key in ("metrics", "stream"):
        assert client.get("/api/runs/missing/" + key).status_code == 404
    assert client.post("/api/jobs/unknown/stop").status_code == 404
    assert client.post("/api/jobs/pretrain", json={"run_id": "../x"}).status_code == 422
    assert client.post("/api/generate/stream", json={}).status_code == 404
    assert not server.gpu.locked()
    url = "/api/tokenizer/inspect"
    assert client.post(url, json={"text": ""}).json()["compression"] == 0
    assert client.post(url, json={"text": 1}).status_code == 422


def wait_job(job: str) -> str:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = client.get("/api/jobs/" + job).json()["status"]
        if state != "running" and not server.gpu.locked():
            return state
        time.sleep(0.01)
    raise AssertionError("worker failed to exit")


def test_jobs_single_gpu_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    def block(cfg: TrainConfig, stop: threading.Event) -> None:
        assert stop.wait(5)

    def fail(cfg: TrainConfig, stop: threading.Event) -> None:
        raise RuntimeError("worker failure")

    monkeypatch.setattr(server, "pretrain", block)
    monkeypatch.setattr(server, "sft", fail)
    job = client.post("/api/jobs/pretrain", json={}).json()["job_id"]
    assert client.post("/api/jobs/sft", json={}).status_code == 409
    assert client.post("/api/generate/stream", json={}).status_code == 409
    assert client.post(f"/api/jobs/{job}/stop").status_code == 200
    assert wait_job(job) == "stopped"
    for _ in range(2):
        job = client.post("/api/jobs/sft", json={}).json()["job_id"]
        assert wait_job(job) == "failed"


def test_streams_handle_partial_write_and_disconnect(tmp_path: Path) -> None:
    async def check() -> None:
        path = tmp_path / "metrics.jsonl"
        raw = '{"text":"日"}\n'.encode()
        path.write_bytes(raw[:-3])
        stream = server.follow(path)
        first = asyncio.create_task(anext(stream))
        await asyncio.sleep(0.01)
        assert not first.done()
        with path.open("ab") as f:
            f.write(raw[-3:] + b'{"step":2}\n')
        assert "日" in await asyncio.wait_for(first, 2)
        assert '"step": 2' in await anext(stream)
        await stream.aclose()

        closed = []

        def parts() -> Iterator[dict]:
            try:
                yield {"text": "hello日"}
                raise AssertionError("continued after disconnect")
            finally:
                closed.append(True)

        async def receive() -> dict:
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            if message["type"] == "http.response.body":
                assert "hello日" in message["body"].decode()
                raise OSError("client disconnected")

        server.acquire()
        response = server.GenerationStream(parts())
        from starlette.requests import ClientDisconnect

        with pytest.raises(ClientDisconnect):
            await response(
                {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send
            )
        assert closed and not server.gpu.locked()

    asyncio.run(check())


def test_follow_replays_metrics_after_truncation(tmp_path: Path) -> None:
    async def check() -> None:
        path = tmp_path / "metrics.jsonl"
        kept = b'{"step":1}\n'
        rolled_back = b'{"step":2,"sample":"' + b"x" * 64 + b'"}\n'
        path.write_bytes(kept + rolled_back)
        stream = server.follow(path)
        try:
            assert await anext(stream) == server.event("metric", {"step": 1})
            assert '"step": 2' in await anext(stream)
            with path.open("r+b") as log:
                log.truncate(len(kept))
                log.seek(len(kept))
                log.write(b'{"step":2,"sample":"resumed"}\n')
            assert await asyncio.wait_for(anext(stream), 2) == server.event(
                "metric", {"step": 1}
            )
            assert await asyncio.wait_for(anext(stream), 2) == server.event(
                "metric", {"step": 2, "sample": "resumed"}
            )
        finally:
            await stream.aclose()

    asyncio.run(check())


def test_stream_success(corpus: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    pretrain(TrainConfig(max_steps=1), device="cpu")
    monkeypatch.setattr(server, "device_name", lambda: "cpu")
    assert client.get("/api/runs").json() == ["pretrain"]
    assert client.get("/api/runs/pretrain/metrics").json()[0]["step"] == 1
    assert client.post("/api/tokenizer/inspect", json={"text": "日本"}).json()["ids"]
    response = client.post(
        "/api/generate/stream", json={"prompt": "a", "max_tokens": 2}
    )
    assert response.status_code == 200 and "event: done" in response.text
    assert not server.gpu.locked()


def test_checkpoints_only_list_supported_selectors(corpus: Tokenizer) -> None:
    pretrain(TrainConfig(max_steps=1), device="cpu")
    latest = checkpoint("pretrain")
    latest.with_name("epoch10.pt").write_bytes(latest.read_bytes())

    response = client.get("/api/checkpoints")
    assert response.status_code == 200
    assert [(item["run_id"], item["which"]) for item in response.json()] == [
        ("pretrain", "best"),
        ("pretrain", "latest"),
    ]
    unsupported = client.post("/api/generate/stream", json={"which": "epoch10"})
    assert unsupported.status_code == 422


def test_listings_only_include_valid_run_ids(corpus: Tokenizer) -> None:
    pretrain(TrainConfig(max_steps=1), device="cpu")
    latest = checkpoint("pretrain")
    invalid_latest = checkpoint("test.v1")
    invalid_latest.parent.mkdir()
    invalid_latest.write_bytes(latest.read_bytes())
    invalid_metrics = invalid_latest.with_name("metrics.jsonl")
    invalid_metrics.write_bytes(latest.with_name("metrics.jsonl").read_bytes())

    with TestClient(server.app) as listing_client:
        runs = listing_client.get("/api/runs")
        assert runs.status_code == 200
        assert runs.json() == ["pretrain"]
        checkpoints = listing_client.get("/api/checkpoints")
        assert checkpoints.status_code == 200
        assert {item["run_id"] for item in checkpoints.json()} == {"pretrain"}
        assert listing_client.get("/api/runs/test.v1/metrics").status_code == 422
        invalid = listing_client.post("/api/generate/stream", json={"run_id": "test.v1"})
        assert invalid.status_code == 422
