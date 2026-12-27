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


def bench(**kwargs):
    return client.post(
        "/api/export/benchmark",
        json={"export_name": "a", "prompt": "a", "max_tokens": 1} | kwargs,
    )


def int8():
    assert post(format="checkpoint", precision="int8").status_code == 201


def test_benchmark_request(trained, monkeypatch):
    from small_llm.config import ExportBenchmarkConfig

    assert bench().status_code == 404
    assert post(export_name="gg").status_code == 201
    gg = bench(export_name="gg")
    assert gg.status_code == 422 and "llama.cpp" in gg.json()["detail"]
    assert post(export_name="hf", format="hf").status_code == 201
    monkeypatch.setattr(
        server, "hf_modules", lambda: pytest.fail("unexpected HF import")
    )
    int8()
    for value in [0, 129, 1.5, "2", True]:
        assert bench(max_tokens=value).status_code == 422
    for change in [
        {"prompt": ""},
        {"prompt": "　 "},
        {"chat": 1},
        {"extra": True},
        {"export_name": "../a"},
    ]:
        assert bench(**change).status_code == 422
    cfg = ExportBenchmarkConfig(export_name="a", prompt=" a ")
    assert cfg.prompt == " a " and cfg.max_tokens == 32 and not cfg.chat
    assert (
        ExportBenchmarkConfig(export_name="a", prompt="a", max_tokens=128).max_tokens
        == 128
    )
    with server.gpu_slot():
        response = bench()
        assert response.status_code == 409 and response.json()["detail"] == "GPU busy"
    assert bench(max_tokens=31).status_code == 422
    assert bench().status_code == 200

    def missing():
        raise RuntimeError("HF dependencies missing")

    monkeypatch.setattr(server, "hf_modules", missing)
    assert bench(export_name="hf").status_code == 503
    (EXPORTS / "hf/adapter_config.json").write_text("{}")
    unexpected_file = bench(export_name="hf")
    assert unexpected_file.status_code == 422
    assert unexpected_file.json()["detail"] == "invalid export files or manifest"
    assert bench().status_code == 200


def test_benchmark_cli_and_retry(trained, monkeypatch):
    from small_llm import benchmark

    int8()
    runner = CliRunner()
    args = [
        "benchmark-export",
        "--export-name",
        "a",
        "--prompt",
        "a",
        "--max-tokens",
        "1",
        "--chat",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["max_tokens"] == 1 and data["chat"]
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise RuntimeError("inference failed")

        patch.setattr(benchmark, "generate_ids", fail)
        assert bench().status_code == 422
        failed = runner.invoke(app, args)
        assert failed.exit_code == 1 and "inference failed" in failed.stderr
    response = bench(chat=True)
    assert response.status_code == 200
    for key in ("fp32", "exported"):
        assert response.json()[key]["token_ids"] == data[key]["token_ids"]
    assert response.json()["comparison"] == data["comparison"]
    assert runner.invoke(app, args[:5] + ["--max-tokens", "0"]).exit_code == 2
    trained.unlink()
    assert bench().status_code == 404
    assert runner.invoke(app, args).exit_code == 1


def test_benchmark_tampering(trained):
    int8()
    folder = EXPORTS / "a"
    manifest = folder / "manifest.json"
    original = json.loads(manifest.read_text())
    for change in [
        {"files": ["../x"]},
        {"path": "../x"},
        {"export_name": "b"},
        {"step": "1"},
        {"source_weight_bytes": 1},
        {"export_weight_bytes": 1},
        {"artifact_bytes": 1},
        {"tokenizer": "0" * 64},
        {"model": original["model"] | {"context_len": 64}},
    ]:
        manifest.write_text(json.dumps(original | change))
        assert bench().status_code == 422
    manifest.write_text(json.dumps(original))
    for path in (folder / "tokenizer.json", manifest, folder, trained):
        other = Path("other")
        path.rename(other)
        path.symlink_to(other.absolute())
        assert bench().status_code == 422
        path.unlink()
        other.rename(path)
    state = read_state(trained)
    save(trained, state | {"step": 2})
    changed = bench()
    assert changed.status_code == 422 and "re-export" in changed.json()["detail"]
    save(trained, state | {"tokenizer": "wrong"})
    assert bench().status_code == 422


def test_benchmark_changed_source_at_same_step(trained):
    int8()
    assert bench().status_code == 200
    state = read_state(trained)
    state["model"]["norm.weight"][0] += 1
    save(trained, state)
    changed = bench()
    assert changed.status_code == 422
    assert "checkpoint SHA-256 mismatch" in changed.json()["detail"]


def test_benchmark_limits(trained):
    state = read_state(trained)
    state["model_config"]["context_len"] = 130
    save(trained, state)
    int8()
    response = client.post(
        "/api/export/benchmark", json={"export_name": "a", "prompt": "a"}
    )
    assert response.status_code == 200
    assert response.json()["max_tokens"] == 32 and not response.json()["chat"]
    assert bench(max_tokens=128).status_code == 200
    assert bench(max_tokens=128, chat=True).status_code == 422


def test_benchmark_hf_config(trained):
    pytest.importorskip("transformers")
    assert post(format="hf", precision="f32").status_code == 201
    assert bench().status_code == 200
    path = EXPORTS / "a/config.json"
    path.write_text(path.read_text().replace('"llama"', '"other"'))
    assert bench().status_code == 422
