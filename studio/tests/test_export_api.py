import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from small_llm import export, server
from small_llm.cli import app
from small_llm.config import EXPORTS, ExportConfig, TrainConfig
from small_llm.tokenizer import TOKENIZER
from small_llm.train_pretrain import checkpoint, pretrain, read_state, save


def client_loop():
    # Some sandboxed event loops cannot wake via socketpair from worker threads.
    loop = asyncio.new_event_loop()

    def tick():
        loop.call_later(0.01, tick)

    tick()
    return loop


client = TestClient(server.app, backend_options={"loop_factory": client_loop})
body = {"run_id": "pretrain", "format": "gguf", "precision": "f16", "export_name": "a"}


@pytest.fixture
def trained(corpus):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    return checkpoint("pretrain")


def post(**kwargs):
    return client.post("/api/export", json=body | kwargs)


def test_routes(trained):
    assert client.get("/api/exports").json() == []
    a = post()
    b = post(export_name="b" * 80, format="hf", precision="bf16")
    assert a.status_code == b.status_code == 201
    assert client.get("/api/exports").json() == [b.json(), a.json()]
    assert post().json() == {"detail": "export already exists: a"}
    assert post().status_code == 409
    with server.gpu_slot():
        response = post(export_name="new")
        assert response.status_code == 409 and response.json() == {"detail": "GPU busy"}
    for change in [
        {"export_name": n} for n in ("", "a" * 81, "../out", "/out", "a.b")
    ] + [
        {"run_id": "../pretrain"},
        {"which": "adapter"},
        {"format": "hf", "precision": "int8"},
        {"format": "checkpoint"},
        {"precision": "bf16"},
        {"path": "elsewhere"},
    ]:
        assert post(**change).status_code == 422
    (EXPORTS / "a/model.gguf").unlink()
    assert export.list_exports() == [b.json()]
    (Path(b.json()["path"]) / "manifest.json").write_text("broken")
    assert export.list_exports() == []


def test_cli(trained):
    args = [
        "export",
        "--run-id",
        "pretrain",
        "--which",
        "latest",
        "--format",
        "checkpoint",
        "--precision",
        "int8",
        "--export-name",
        "example",
    ]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == export.list_exports()[0]
    failed = runner.invoke(app, args)
    assert failed.exit_code == 1 and "already exists" in failed.stderr
    assert runner.invoke(app, [*args[:-1], ".."]).exit_code == 2
    assert runner.invoke(app, args[:-2]).exit_code == 2


def test_missing_and_corrupt(trained):
    assert post(run_id="missing").status_code == 404
    trained.rename(checkpoint("pretrain", "adapter"))
    assert post().status_code == 404
    trained.write_bytes(b"broken")
    assert post().status_code == 422


@pytest.mark.parametrize(
    "damage",
    [
        "fingerprint",
        "tie",
        "key",
        "dtype",
        "shape",
        "nan",
        "f16",
        "bf16",
        "q8_0",
        "adapter",
    ],
)
def test_invalid_weights(trained, damage):
    state = read_state(trained)
    w = state["model"]
    name = "blocks.0.attn.out.weight"
    change = {}
    if damage == "fingerprint":
        state["tokenizer"] = "wrong"
    elif damage == "tie":
        w["head.weight"] = w["embed.weight"] + 1
    elif damage == "key":
        del w[name]
    elif damage == "dtype":
        w[name] = w[name].long()
    elif damage == "shape":
        w[name] = w[name][:1]
    elif damage == "adapter":
        state["artifact_kind"] = "lora"
    else:
        w[name][0, 0] = (
            float("nan") if damage == "nan" else torch.finfo(torch.float32).max
        )
        if damage == "bf16":
            change = {"format": "hf", "precision": damage}
        elif damage == "q8_0":
            change = {"precision": damage}
    save(trained, state)
    assert post(**change).status_code == 422
    assert not list(EXPORTS.glob("*"))


def test_tokenizer(trained):
    TOKENIZER.unlink()
    assert post().status_code == 404
    TOKENIZER.write_text("{")
    assert post().status_code == 422


@pytest.mark.parametrize(
    "target",
    [
        "exports",
        "exports/a",
        "runs",
        "runs/pretrain",
        "runs/pretrain/latest.pt",
        "data",
        "data/tokenizer.json",
    ],
)
def test_links(trained, target):
    path = Path(target)
    path.parent.mkdir(exist_ok=True)
    other = Path("outside")
    if path.exists():
        path.rename(other)
    else:
        other.mkdir()
    path.symlink_to(other.absolute())
    assert post().status_code == 422
    with pytest.raises(ValueError):
        export.export_model(ExportConfig(**body))
    assert not (other / "model.gguf").exists()


def test_list_links(trained):
    assert post().status_code == 201
    path = EXPORTS / "a"
    for p in (path / "model.gguf", path / "manifest.json", path):
        hidden = p.with_name(".hidden")
        p.rename(hidden)
        p.symlink_to(hidden.absolute())
        assert export.list_exports() == []
        p.unlink()
        hidden.rename(p)


def test_race(trained, monkeypatch):
    barrier = Barrier(2)
    rename = Path.rename

    def collide(path, dest):
        barrier.wait(timeout=10)
        return rename(path, dest)

    monkeypatch.setattr(Path, "rename", collide)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [
            pool.submit(export.export_model, ExportConfig(**body)) for _ in range(2)
        ]
    assert sum(isinstance(f.exception(), FileExistsError) for f in results) == 1
    assert len(export.list_exports()) == 1 and not list(EXPORTS.glob(".tmp-*"))


def test_io_retry(trained, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(export, "_json", fail)
        assert post().status_code == 500
    assert not list(EXPORTS.iterdir())
    assert post().status_code == 201


def test_gguf_requires_bytelevel(trained, corpus):
    from tokenizers.pre_tokenizers import Whitespace

    from small_llm.tokenizer import fingerprint

    corpus.pre_tokenizer = Whitespace()
    corpus.save(str(TOKENIZER))
    state = read_state(trained)
    state["tokenizer"] = fingerprint(corpus)
    save(trained, state)
    response = post()
    assert response.status_code == 422
    assert "ByteLevel" in response.json()["detail"]
