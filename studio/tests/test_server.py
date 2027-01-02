import asyncio
import json
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer

from small_llm import export, ollama, server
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


def test_jobs_single_gpu_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)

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
    row = client.get("/api/runs/pretrain/metrics").json()[0]
    assert row["step"] == 1 and row["lr"] >= 0 and row["tokens_per_second"] >= 0
    assert row["vram"] == 0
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
        invalid = listing_client.post(
            "/api/generate/stream", json={"run_id": "test.v1"}
        )
        assert invalid.status_code == 422


def test_summary_metrics_and_legacy(corpus):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    latest = checkpoint("pretrain")
    latest.write_bytes(b"invalid")
    metrics = latest.with_name("metrics.jsonl")
    metrics.write_bytes(
        b'{"step":1,"val_loss":0,"val_reward":2}\ninvalid\n'
        b'{"step":2,"loss":0,"val_loss":null,"tokens_per_second":0}\n'
        b'{"step":3,"loss":NaN}\n{"step":4}'
    )
    model = Path("data/hf-models/local")
    model.mkdir(parents=True)
    adapter = Path("runs/hf/adapter")
    adapter.mkdir(parents=True)
    (adapter / "studio.json").write_text(json.dumps({"base": str(model.resolve())}))
    Path("runs/bad").mkdir()
    Path("runs/bad/adapter.pt").write_bytes(b"broken")
    Path("runs/bad.name").mkdir()
    bad, hf, old = client.get("/api/runs/summary").json()
    assert bad["config"] is None and bad["warnings"]
    assert hf["kind"] == "hf-sft" and hf["config"]["model"] == str(model)
    assert not hf["has_metrics"] and hf["warnings"]
    assert old["kind"] == "pretrain" and old["config_source"] == "best.pt"
    assert old["config"]["max_steps"] == 1 and len(old["warnings"]) == 2
    assert old["step"] == old["val_reward"] == 2
    assert old["loss"] == old["val_loss"] == old["tokens_per_second"] == 0
    assert client.get("/api/runs").json() == ["pretrain"]
    rows = client.get("/api/runs/pretrain/metrics").json()
    assert [r["step"] for r in rows] == [1, 2]
    assert not {"lr", "tokens_per_second", "vram"}.intersection(rows[0])


def test_fresh_config_and_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    url = "/api/jobs/sft"
    fresh = url + "?fresh=true"
    body = {"run_id": "x", "lora": {"targets": ["attn.out"]}, "seed": 0}
    config = Path("runs/x/run_config.json")

    def train(cfg, stop):
        if cfg.max_steps == 99:
            raise ValueError
        if not cfg.resume:
            assert json.loads(config.read_bytes())["config"] == cfg.model_dump(
                mode="json"
            )

    monkeypatch.setattr(server, "sft", train)
    assert client.get("/api/runs/summary").json() == []
    assert client.post(fresh, json=body | {"resume": True}).status_code == 422
    job = client.post(fresh, json=body).json()
    assert wait_job(job["job_id"]) == "completed"
    saved = json.loads(config.read_bytes())
    assert saved["version"] == 1 and saved["kind"] == "sft"
    assert saved["config"]["lora"]["targets"] == ["attn.out"]
    assert client.post(fresh, json=body | {"seed": 1}).status_code == 409
    for steps, status in [(99, "failed"), (100, "completed")]:
        job = client.post(url, json=body | {"resume": True, "max_steps": steps}).json()
        assert wait_job(job["job_id"]) == status
        (row,) = client.get("/api/runs/summary").json()
        assert row["status"] == status and row["config"]["seed"] == 0
        assert row["config"]["max_steps"] == (50 if steps == 99 else steps)
    assert client.get("/api/runs").json() == []


def test_failed_sft_releases_run_id(corpus, monkeypatch):
    monkeypatch.setattr("small_llm.train_sft.device_name", lambda: "cpu")
    for url in ("/api/jobs/sft", "/api/jobs/sft?fresh=true"):
        response = client.post(url, json={"run_id": "x"})
        assert response.status_code == 200
        assert wait_job(response.json()["job_id"]) == "failed"
        assert not Path("runs/x").exists()

    pretrain(TrainConfig(max_steps=1), device="cpu")
    adapter = {"run_id": "low", "max_steps": 1, "batch_size": 1, "lora": {"rank": 2}}
    job = client.post("/api/jobs/sft", json=adapter).json()
    assert wait_job(job["job_id"]) == "completed"
    result = client.post("/api/lora/merge", json={"adapter_run": "low", "run_id": "x"})
    assert result.status_code == 200
    assert checkpoint("x").is_file()


@pytest.mark.parametrize("existing", [True, False])
def test_failed_sft_keeps_existing_run_or_artifacts(tmp_path, monkeypatch, existing):
    monkeypatch.chdir(tmp_path)
    output = Path("runs/x")
    if existing:
        output.mkdir(parents=True)

    def fail(cfg, stop):
        if not existing:
            (output / "metrics.jsonl").write_text("{}")
        raise RuntimeError("training failed")

    monkeypatch.setattr(server, "sft", fail)
    job = client.post("/api/jobs/sft", json={"run_id": "x"}).json()
    assert wait_job(job["job_id"]) == "failed"
    assert (output / "run_config.json").is_file()
    if not existing:
        assert (output / "metrics.jsonl").read_text() == "{}"


def test_launch_cleanup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def fail(*args):
        raise OSError

    monkeypatch.setattr(threading.Thread, "start", fail)
    with pytest.raises(server.HTTPException) as exc:
        server.start(TrainConfig(), fresh=True)
    assert exc.value.status_code == 500
    assert not server.gpu.locked() and not Path("runs/pretrain").exists()


@pytest.mark.parametrize("root", ["runs", "exports"])
def test_delete_boundaries(tmp_path, monkeypatch, root):
    monkeypatch.chdir(tmp_path)
    base = Path(root)
    url = f"/api/{root}/"
    sibling = base / "other"
    sibling.mkdir(parents=True)
    marker = sibling / "keep"
    marker.touch()
    for invalid in ["x" * 81, "a.b", "%20", "あ", "a%5Cb"]:
        assert client.delete(url + invalid).status_code == 422
    for invalid in ["", "%2e%2e%2fother", "%2fother"]:
        assert client.delete(url + invalid).status_code in (404, 405, 422)
    for name in ("a", "x" * 80):
        (base / name).mkdir()
        assert client.delete(url + name).status_code == 200
        assert client.delete(url + name).status_code == 404
    target = base / "a"
    target.touch()
    assert client.delete(url + "a").status_code == 422
    target.unlink()
    for link in [sibling, tmp_path, tmp_path / "missing"]:
        target.symlink_to(link.absolute())
        assert client.delete(url + "a").status_code == 422
        target.unlink()
    target.mkdir()
    for link in [sibling, tmp_path, tmp_path / "missing"]:
        (target / "link").symlink_to(link.absolute())
        assert client.delete(url + "a").status_code == 422
        (target / "link").unlink()
    base.rename("original")
    base.symlink_to("original")
    assert client.delete(url + "a").status_code == 422
    assert marker.exists() and target.exists()


def test_delete_lock_and_replacement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = Path("runs/a")
    target.mkdir(parents=True)
    keep = Path("runs/b")
    keep.mkdir()
    (keep / "sentinel").touch()
    entered, release = threading.Event(), threading.Event()
    original = server.paths.check_tree

    def pause(*args, **kwargs):
        original(*args, **kwargs)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(server.paths, "check_tree", pause)
    with ThreadPoolExecutor(1) as pool:
        deletion = pool.submit(client.delete, "/api/runs/a")
        assert entered.wait(5)
        try:
            assert (
                client.post(
                    "/api/jobs/pretrain?fresh=true", json={"run_id": "a"}
                ).status_code
                == 409
            )
            assert client.delete("/api/exports/b").status_code == 409
            target.rename("runs/original")
            target.symlink_to("b")
        finally:
            release.set()
        assert deletion.result().status_code == 422
    assert (keep / "sentinel").exists() and not server.gpu.locked()


def test_metrics_disappear(tmp_path):
    async def check():
        path = tmp_path / "metrics.jsonl"
        path.write_text('{"step":1}\n')
        stream = server.follow(path)
        assert "metric" in await anext(stream)
        path.unlink()
        assert await asyncio.wait_for(anext(stream, None), 1) is None

    asyncio.run(check())


ORIGIN = "http://127.0.0.1:8765"
CREATE = "/api/exports/story/ollama/create"
LOCAL = TestClient(
    server.app, base_url=ORIGIN, client=("127.0.0.1", 1234), headers={"origin": ORIGIN}
)
REGISTER = {"model_tag": "story", "confirmed": True, "export_created_at": 123.5}
STORY = Path("exports/story")


@pytest.fixture
def registration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    STORY.mkdir(parents=True)
    (STORY / "model.gguf").write_bytes(b"GGUF")
    manifest = export.Manifest(
        export_name="story",
        run_id="test",
        format="gguf",
        precision="f16",
        created_at=123.5,
        step=1,
        path=str(STORY),
        files=["model.gguf"],
        tokenizer="0" * 64,
        model={"context_len": 256},
        source_weight_bytes=4,
        export_weight_bytes=4,
        artifact_bytes=4,
        cosine_similarity=1,
        max_abs_diff=0,
    )
    (STORY / "manifest.json").write_text(manifest.model_dump_json())
    monkeypatch.setattr(ollama.shutil, "which", Mock(return_value="/usr/bin/ollama"))
    monkeypatch.setattr(ollama, "get_status", Mock(return_value={"available": True}))
    launch = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(subprocess, "run", launch)
    return launch


def test_register_local_only(registration):
    for headers in [
        {"origin": "https://127.0.0.1:8765"},
        {"origin": "http://127.0.0.1"},
        {"origin": "null"},
        {"host": "remote", "origin": "http://remote"},
        {"x-forwarded-for": "127.0.0.1"},
        {"x-forwarded-proto": "http"},
    ]:
        assert LOCAL.post(CREATE, json=REGISTER, headers=headers).status_code == 403
    remote = TestClient(server.app, base_url=ORIGIN, client=("192.0.2.1", 1234))
    assert (
        remote.post(CREATE, json=REGISTER, headers={"origin": ORIGIN}).status_code
        == 403
    )
    assert (
        LOCAL.post(
            CREATE, content="bad", headers={"content-type": "text/plain"}
        ).status_code
        == 415
    )
    for change in [
        {"confirmed": False},
        {"confirmed": 1},
        {"confirmed": "true"},
        {"extra": 1},
        {"export_created_at": 0},
        {"export_created_at": True},
        {"export_created_at": "123.5"},
        {"model_tag": "--bad"},
    ]:
        assert LOCAL.post(CREATE, json=REGISTER | change).status_code == 422
    assert (
        LOCAL.post(CREATE, json=REGISTER | {"export_created_at": 100}).status_code
        == 409
    )
    assert (
        LOCAL.post(CREATE.replace("story", "missing"), json=REGISTER).status_code == 404
    )
    assert (
        LOCAL.post(CREATE.replace("story", "bad.name"), json=REGISTER).status_code
        == 422
    )
    registration.assert_not_called()


@pytest.mark.parametrize(
    "item",
    [
        "exports",
        "exports/story",
        "exports/story/manifest.json",
        "exports/story/model.gguf",
    ],
)
def test_registration_symlinks(registration, item):
    path = Path(item)
    target = path.rename(path.with_name("other"))
    path.symlink_to(target.absolute())
    assert LOCAL.post(CREATE, json=REGISTER).status_code == 422
    registration.assert_not_called()


@pytest.mark.parametrize(
    "issue",
    ["size", "extra", "extra-after-copy", "hf", "replace", "grow", "io", "name", "path"],
)
def test_registration_files(registration, monkeypatch, issue):
    model = STORY / "model.gguf"
    metadata = STORY / "manifest.json"
    if issue == "size":
        model.write_bytes(b"bad")
    elif issue == "extra":
        (STORY / "extra.txt").touch()
    elif issue in ("hf", "name", "path"):
        data = json.loads(metadata.read_bytes())
        if issue == "hf":
            model.unlink()
            files = export.FILES["hf"]
            for filename in files:
                (STORY / filename).write_bytes(b"x")
            data.update(format="hf", files=files, artifact_bytes=len(files))
        else:
            data["export_name" if issue == "name" else "path"] = "other"
        metadata.write_text(json.dumps(data))
    else:
        copy = export._copy_gguf

        def changed(source, dest, size):
            if issue == "io":
                raise OSError("private")
            if issue == "extra-after-copy":
                copy(source, dest, size)
                (STORY / "extra.txt").touch()
                return
            if issue == "replace":
                model.unlink()
                model.write_bytes(b"same")
            else:
                model.write_bytes(b"longer")
            copy(source, dest, size)
            assert dest.read_bytes() == (b"GGUF" if issue == "replace" else b"long")

        monkeypatch.setattr(export, "_copy_gguf", changed)
    result = LOCAL.post(CREATE, json=REGISTER)
    assert result.status_code == (500 if issue == "io" else 422)
    assert "private" not in result.text
    registration.assert_not_called()


def test_registration_ignores_manual_modelfile(registration, monkeypatch):
    manual = STORY / "Modelfile"
    guide = LOCAL.get(CREATE.removesuffix("/create")).json()
    contents = guide["modelfile"] + "PARAMETER temperature 1.5\n"
    manual.write_text(contents, encoding="utf-8")
    open_fd = export.os.open
    open_path = Path.open

    def guarded_fd(path, *args, dir_fd=None, **kwargs):
        assert Path(path).name != "Modelfile"
        return open_fd(path, *args, dir_fd=dir_fd, **kwargs)

    def guarded_path(path, *args, **kwargs):
        assert path.absolute() != manual.absolute()
        return open_path(path, *args, **kwargs)

    def launch(argv, **kwargs):
        assert Path(argv[-1]).read_text(encoding="utf-8") == guide["modelfile"]
        return Mock(returncode=0)

    registration.side_effect = launch
    with monkeypatch.context() as guard:
        guard.setattr(export.os, "open", guarded_fd)
        guard.setattr(Path, "open", guarded_path)
        response = LOCAL.post(CREATE, json=REGISTER)
    assert response.status_code == 201
    registration.assert_called_once()
    assert manual.read_text(encoding="utf-8") == contents


@pytest.mark.parametrize(
    "outcome,status",
    [
        ("ok", 201),
        ("missing", 503),
        ("offline", 503),
        ("failed", 502),
        ("timeout", 504),
    ],
)
def test_registration_result(registration, outcome, status, monkeypatch):
    guide = LOCAL.get(CREATE.removesuffix("/create")).json()
    assert guide["export_created_at"] == REGISTER["export_created_at"]

    def contents():
        return {p.name: p.read_bytes() for p in STORY.iterdir()}

    original = contents()
    if outcome == "missing":
        ollama.shutil.which.return_value = None
    if outcome == "offline":
        ollama.get_status.return_value = {"available": False}
    locations = []
    temp = server.tempfile.TemporaryDirectory

    def track(**kwargs):
        directory = temp(**kwargs)
        locations.append(Path(directory.name))
        return directory

    monkeypatch.setattr(server.tempfile, "TemporaryDirectory", track)

    def launch(argv, **kwargs):
        directory = kwargs["cwd"]
        assert directory == locations[0] and not directory.is_relative_to(
            STORY.absolute()
        )
        assert (directory / "model.gguf").read_bytes() == b"GGUF"
        text = Path(argv[-1]).read_text()
        assert "FROM ./model.gguf\nPARAMETER num_ctx 256" in text
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(argv, 120, output=b"private")
        return Mock(returncode=int(outcome == "failed"), stderr=b"private")

    registration.side_effect = launch
    response = LOCAL.post(CREATE, json=REGISTER)
    assert response.status_code == status and "private" not in response.text
    assert locations and not any(path.exists() for path in locations)
    assert contents() == original
    assert export.read_export("story", strict_files=True)
    if status == 201:
        assert response.json() == {
            "export_name": "story",
            "model_tag": "story:latest",
            "registered": True,
        }
    assert registration.call_count == int(status != 503)
