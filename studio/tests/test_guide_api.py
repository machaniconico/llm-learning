import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from small_llm import server
from small_llm.config import DATA
from small_llm.data import build_data

client = TestClient(server.app)


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    DATA.mkdir()


def status() -> dict:
    response = client.get("/api/workspace/status")
    assert response.status_code == 200
    return response.json()


def corpus_file() -> Path:
    path = DATA / "corpus.jsonl"
    path.write_text('{"text":"Hello 日本語"}\n' * 20)
    return path


def run(kind: str, body: dict, expected: str = "completed") -> None:
    response = client.post(f"/api/jobs/{kind}", json=body)
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] != "running" and not server.gpu.locked():
            assert job["status"] == expected, job
            return
        time.sleep(0.01)
    pytest.fail("job did not release lock")


def test_empty_workspace() -> None:
    assert status() == {
        "corpus": {"ready": False, "docs": 0, "bytes": 0},
        "demos": {"sft": False, "dpo": False, "grpo": False},
        "tokenizer": {
            "ready": False,
            "vocab_size": None,
            "train_tokens": 0,
            "val_tokens": 0,
        },
        "checkpoints_count": 0,
        "lora_count": 0,
        "hf_count": 0,
    }


def test_prepare_and_train(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "small_llm.data.documents", lambda name, source: iter(["abc日本語"] * 100)
    )
    run("data", {"name": "wiki-ja", "max_docs": 20})
    assert status()["corpus"] == {
        "ready": True,
        "docs": 20,
        "bytes": (DATA / "corpus.jsonl").stat().st_size,
    }
    run("tokenizer", {"vocab_size": 262})
    tok = status()["tokenizer"]
    assert tok["ready"] and tok["vocab_size"] == 262
    assert tok["train_tokens"] > tok["val_tokens"] > 0


@pytest.mark.parametrize("name", ["sft", "dpo", "grpo"])
def test_demo(name: str) -> None:
    run("data", {"name": f"{name}-demo"})
    assert status()["demos"][name]
    assert not status()["corpus"]["ready"]


@pytest.mark.parametrize(
    "file", ["tokenizer.json", "train.bin", "val.json", "train.json"]
)
def test_corruption(file: str) -> None:
    path = corpus_file()
    build_data(262)
    (DATA / file).write_bytes(b"bad")
    path.write_bytes(b"\xff")
    (Path("runs") / "broken").mkdir(parents=True)
    Path("runs/broken/latest.pt").write_bytes(b"bad")
    result = status()
    assert not result["corpus"]["ready"]
    assert not result["tokenizer"]["ready"]
    assert result["checkpoints_count"] == 0


def test_invalid_requests() -> None:
    assert client.post("/api/jobs/tokenizer", json={}).status_code == 422
    corpus_file()
    for kind, body in [
        ("data", {"name": "custom"}),
        ("data", {"max_docs": 0}),
        ("data", {"max_docs": 200001}),
        ("data", {"max_bytes": 1023}),
        ("tokenizer", {"vocab_size": 261}),
        ("tokenizer", {"vocab_size": 65537}),
    ]:
        assert client.post(f"/api/jobs/{kind}", json=body).status_code == 422
    assert not server.gpu.locked()


def test_minimum_tokenizer_vocab() -> None:
    corpus_file()
    run("tokenizer", {"vocab_size": 262})
    assert status()["tokenizer"]["vocab_size"] == 262


@pytest.mark.parametrize(
    "kind,helper", [("data", "prepare"), ("tokenizer", "build_data")]
)
def test_busy_and_failure(
    kind: str, helper: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_file()
    with server.gpu:
        assert client.post(f"/api/jobs/{kind}", json={}).status_code == 409

    def fail(*args: object) -> None:
        assert server.gpu.locked()
        raise RuntimeError("worker failure")

    monkeypatch.setattr(server, helper, fail)
    run(kind, {}, "failed")


def test_artifact_counts(corpus) -> None:
    server.pretrain(server.TrainConfig(run_id="custom", max_steps=1), device="cpu")
    adapter = Path("runs/low/adapter.pt")
    adapter.parent.mkdir()
    adapter.touch()
    hf = Path("runs/hf/adapter")
    hf.mkdir(parents=True)
    for name in server.HF_FILES:
        (hf / name).touch()
    result = status()
    assert result["checkpoints_count"] == 2
    assert result["lora_count"] == result["hf_count"] == 1
    assert not any(c["posttrained"] for c in server.checkpoints())
