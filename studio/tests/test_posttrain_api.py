import asyncio
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import test_hf
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect
from typer.testing import CliRunner

from small_llm import cli, server, train_hf
from small_llm.config import DPOConfig, GRPOConfig, HFSFTConfig, SFTConfig, TrainConfig
from small_llm.data import prepare
from small_llm.train_pretrain import pretrain

tiny_model = test_hf.tiny
MODEL = Path("data/hf-models/tiny")
MERGE = {"adapter_run": "low", "run_id": "merged"}
HF_JOB = {"model": str(MODEL)}
HF_STREAM = "/api/hf/generate/stream"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "device_name", lambda: "cpu")
    with TestClient(server.app) as client:
        yield client
    assert not server.gpu.locked()


def wait(client, response, expected="completed"):
    assert response.status_code == 200, response.text
    job = response.json()
    assert {"run_id", "job_id", "status"} <= job.keys()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get("/api/jobs/" + job["job_id"]).json()
        if job["status"] != "running" and not server.gpu.locked():
            assert job["status"] == expected, job
            return
        time.sleep(0.01)
    pytest.fail(str(job))


def test_posttrain_pipeline(corpus, client, monkeypatch):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    monkeypatch.setattr("small_llm.train_sft.device_name", lambda: "cpu")
    monkeypatch.setattr("small_llm.train_dpo.device_name", lambda: "cpu")
    monkeypatch.setattr("small_llm.train_grpo.device_name", lambda: "cpu")
    common = {"max_steps": 1, "batch_size": 1}
    wait(
        client,
        client.post(
            "/api/jobs/sft",
            json=common
            | {"source_which": "best", "run_id": "low", "lora": {"rank": 2}},
        ),
    )
    assert client.get("/api/lora/adapters").json() == ["low"]
    assert client.post("/api/lora/merge", json=MERGE).json() == {
        "run_id": "merged",
        "which": "latest",
    }
    assert client.post("/api/lora/merge", json=MERGE).status_code == 422
    prepare("dpo-demo")
    prepare("grpo-demo")
    wait(
        client,
        client.post(
            "/api/jobs/dpo",
            json=common
            | {"source": "merged", "reference": "pretrain", "reference_which": "best"},
        ),
    )
    wait(
        client,
        client.post(
            "/api/jobs/grpo",
            json=common
            | {
                "source": "dpo",
                "source_which": "best",
                "group_size": 2,
                "max_new_tokens": 2,
            },
        ),
    )
    for run in ("merged", "dpo", "grpo"):
        result = client.post(
            "/api/generate/stream",
            json={"run_id": run, "max_tokens": 1, "prompt": "Q", "chat": True},
        )
        assert result.text.endswith(server.event("done", {}))
    assert all(
        item["run_id"] != "low" for item in client.get("/api/checkpoints").json()
    )


def test_hf_roundtrip_api(client, tiny_model, monkeypatch):
    _, cfg = tiny_model
    MODEL.parent.mkdir(parents=True)
    cfg.model.rename(MODEL)
    monkeypatch.setattr(train_hf, "device_name", lambda: "cpu")
    wait(
        client,
        client.post(
            "/api/jobs/hf-sft", json=HF_JOB | {"batch_size": 1, "max_steps": 1}
        ),
    )
    assert client.get("/api/hf/adapters").json() == {
        "available": True,
        "adapters": ["hf-sft"],
    }
    body = {"prompt": "Q", "max_tokens": 2, "top_k": 1}
    result = client.post(HF_STREAM, json=body)
    assert result.headers["content-type"].startswith("text/event-stream")
    assert result.text.endswith(server.event("done", {}))
    assert "event: token" in result.text
    for line in result.text.splitlines():
        if line.startswith("data: ") and line != "data: {}":
            assert json.loads(line[6:])["top"] == []
    assert client.post(HF_STREAM, json=body | {"prompt": "Q" * 100}).status_code == 422
    assert client.post(HF_STREAM, json=body | {"max_tokens": 0}).text == server.event(
        "done", {}
    )
    adapter = Path("runs/hf-sft/adapter")
    (adapter / "adapter_model.safetensors").unlink()
    assert client.get("/api/hf/adapters").json()["adapters"] == []
    assert client.post(HF_STREAM, json=body).status_code == 404


@pytest.mark.parametrize(
    "kind,options",
    [
        ("sft", {"lora": {"rank": 0}}),
        ("dpo", {"beta": 0}),
        ("dpo", {"source_which": "x"}),
        ("grpo", {"group_size": 9}),
        ("grpo", {"reference": "../bad"}),
        ("hf-sft", HF_JOB | {"resume": True}),
        ("hf-sft", {"model": "data/other"}),
        ("hf-sft", {"model": "data/hf-models"}),
        ("hf-sft", HF_JOB | {"rank": 0}),
    ],
)
def test_reject_config(client, kind, options):
    assert client.post("/api/jobs/" + kind, json=options).status_code == 422


@pytest.mark.parametrize("kind", ["sft", "dpo", "grpo", "hf-sft"])
def test_paths(client, kind):
    MODEL.mkdir(parents=True)
    Path("data/link.jsonl").symlink_to("../bad.jsonl")
    Path("data/wrong.jsonl").symlink_to("wrong.txt")
    url = "/api/jobs/" + kind
    body = HF_JOB if kind == "hf-sft" else {}
    for dataset in [
        "data/../bad.jsonl",
        "data/link.jsonl",
        "data/wrong.jsonl",
        "data/wrong.txt",
    ]:
        assert client.post(url, json=body | {"dataset": dataset}).status_code == 422
    assert client.post(url, json=body | {"run_id": "../bad"}).status_code == 422


def test_invalid_artifacts(client, monkeypatch):
    monkeypatch.setattr(server, "hf_modules", lambda: None)
    MODEL.mkdir(parents=True)
    (MODEL / "model.safetensors").symlink_to(Path("outside").absolute())
    assert client.post("/api/jobs/hf-sft", json=HF_JOB).status_code == 422
    link = MODEL.with_name("link")
    link.symlink_to(Path("data").absolute())
    assert client.post("/api/jobs/hf-sft", json={"model": str(link)}).status_code == 422
    for url, body in [(HF_STREAM, {"prompt": "Q"}), ("/api/lora/merge", MERGE)]:
        assert client.post(url, json=body).status_code == 404
        assert client.post(url, json=body | {"run_id": "../x"}).status_code == 422
    path = Path("runs/low")
    path.mkdir(parents=True)
    (path / "adapter.pt").write_bytes(b"bad")
    assert client.post("/api/lora/merge", json=MERGE).status_code == 422
    (path / "adapter.pt").unlink()
    (path / "adapter.pt").symlink_to(Path("outside").absolute())
    assert client.post("/api/lora/merge", json=MERGE).status_code == 422
    (path / "adapter").symlink_to(Path("outside").absolute())
    assert (
        client.post(HF_STREAM, json={"run_id": "low", "prompt": "Q"}).status_code == 422
    )


def test_missing_extra(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", None)
    assert client.get("/api/hf/adapters").json() == {"available": False, "adapters": []}
    for url, body in [(HF_STREAM, {"prompt": "Q"}), ("/api/jobs/hf-sft", HF_JOB)]:
        r = client.post(url, json=body)
        assert r.status_code == 503 and "uv sync --extra hf" in r.text
    for args in [["train", "hf-sft", "--model", str(MODEL)], ["hf-generate", "Q"]]:
        result = CliRunner().invoke(cli.app, args)
        assert result.exit_code != 0
        assert (
            "uv sync --extra hf" in result.output
            and "uv run --extra hf" in result.output
        )
    assert client.get("/api/runs").json() == []


@pytest.mark.parametrize("first", ["pretrain", "dpo", "grpo", "hf-sft"])
def test_exclusion_stop(client, monkeypatch, first):
    MODEL.mkdir(parents=True)
    monkeypatch.setattr(server, "hf_modules", lambda: None)
    monkeypatch.setattr(
        server, first.replace("-", "_"), lambda cfg, stop: stop.wait(10)
    )
    job = client.post("/api/jobs/" + first, json=HF_JOB if first == "hf-sft" else {})
    try:
        for url, body in [
            ("/api/jobs/pretrain", {}),
            ("/api/kit/prepare", {}),
            ("/api/jobs/sft", {"lora": {}}),
            ("/api/jobs/dpo", {}),
            ("/api/jobs/grpo", {}),
            ("/api/jobs/hf-sft", HF_JOB),
            ("/api/lora/merge", MERGE),
            ("/api/generate/stream", {}),
            (HF_STREAM, {"prompt": "Q"}),
        ]:
            response = client.post(url, json=body)
            assert (
                response.status_code == 409 and response.json()["detail"] == "GPU busy"
            )
    finally:
        client.post("/api/jobs/" + job.json()["job_id"] + "/stop")
        wait(client, job, "stopped")


def test_simultaneous_jobs(client, monkeypatch):
    barrier = threading.Barrier(3, timeout=5)

    def launch(kind):
        barrier.wait()
        return client.post("/api/jobs/" + kind, json={})

    for kind in ("pretrain", "dpo", "grpo"):
        monkeypatch.setattr(server, kind, lambda cfg, stop: stop.wait(10))
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(launch, ["pretrain", "dpo", "grpo"]))
    assert sorted(r.status_code for r in results) == [200, 409, 409]
    accepted = next(r for r in results if r.status_code == 200)
    client.post("/api/jobs/" + accepted.json()["job_id"] + "/stop")
    wait(client, accepted, "stopped")


def test_worker_errors(client, monkeypatch):
    def fail(*args):
        raise RuntimeError("failed")

    monkeypatch.setattr(server, "dpo", fail)
    wait(client, client.post("/api/jobs/dpo", json={}), "failed")
    before = dict(server.jobs)
    monkeypatch.setattr(threading.Thread, "start", fail)
    with pytest.raises(RuntimeError, match="failed"):
        server.start_grpo(GRPOConfig())
    assert server.jobs == before and not server.signals


@pytest.mark.parametrize(
    "disconnect", ["http.response.start", "http.response.body", "exception"]
)
def test_generation_exclusion_disconnect(client, disconnect):
    def parts():
        yield {"id": 1, "text": "a", "top": []}
        raise RuntimeError("stream failure")

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        assert client.post("/api/jobs/dpo", json={}).status_code == 409
        assert client.post("/api/jobs/pretrain", json={}).status_code == 409
        if message["type"] == disconnect:
            raise OSError("disconnected")

    server.acquire()
    response = server.GenerationStream(parts())
    with pytest.raises(RuntimeError if disconnect == "exception" else ClientDisconnect):
        asyncio.run(
            response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        )


@pytest.mark.parametrize("name", ["dpo-demo", "grpo-demo"])
def test_demo_cli(client, name):
    result = CliRunner().invoke(cli.app, ["data", "prepare", name])
    assert result.exit_code == 0
    assert len(Path(result.stdout.strip()).read_text().splitlines()) == 4


@pytest.mark.parametrize(
    "kind,config,options",
    [
        ("sft", SFTConfig(), ""),
        (
            "sft",
            SFTConfig(
                lora={"rank": 2, "alpha": 4, "dropout": 0.2}, source_which="best"
            ),
            "--lora --lora-rank 2 --lora-alpha 4 --lora-dropout 0.2 --source-which best",
        ),
        (
            "dpo",
            DPOConfig(
                beta=0.2,
                source="a",
                source_which="best",
                reference="b",
                reference_which="latest",
                resume=True,
                compile=True,
            ),
            "--beta .2 --source a --source-which best --reference b --reference-which latest --resume --compile",
        ),
        (
            "grpo",
            GRPOConfig(
                group_size=2,
                max_new_tokens=4,
                kl_beta=0,
                clip_eps=0.1,
                policy_updates=3,
                max_steps=2,
                batch_size=1,
                lr=0.01,
            ),
            "--group-size 2 --max-new-tokens 4 --kl-beta 0 --clip-eps .1 --policy-updates 3 --max-steps 2 --batch-size 1 --lr .01",
        ),
        (
            "hf-sft",
            HFSFTConfig(
                model=MODEL,
                rank=2,
                alpha=3,
                dropout=0.1,
                max_length=42,
                run_id="hf",
                dataset="data/x.jsonl",
            ),
            "--model data/hf-models/tiny --lora-rank 2 --lora-alpha 3 --lora-dropout .1 --max-length 42 --run-id hf --dataset data/x.jsonl",
        ),
    ],
)
def test_train_cli(monkeypatch, kind, config, options):
    calls = []
    monkeypatch.setattr(cli, kind.replace("-", "_"), calls.append)
    runner = CliRunner()
    help_result = runner.invoke(
        cli.app,
        ["train", kind, "--help"],
        env={"NO_COLOR": "1", "COLUMNS": "180", "TERM": "dumb", "FORCE_COLOR": ""},
    )
    assert help_result.exit_code == 0 and "--dataset" in help_result.output
    result = runner.invoke(cli.app, ["train", kind, *options.split()])
    assert result.exit_code == 0, result.output
    assert calls == [config]


def test_merge_generate_cli(monkeypatch):
    monkeypatch.setattr(cli, "merge_adapter_run", lambda src, out: f"{src}/{out}")
    runner = CliRunner()
    result = runner.invoke(
        cli.app, ["lora", "merge", "--adapter-run", "low", "--run-id", "out"]
    )
    assert result.exit_code == 0 and result.stdout.strip() == "low/out"
    monkeypatch.setattr(
        cli,
        "hf_generate",
        lambda prompt, cfg: [{"text": f"{prompt}/{cfg.run_id}/{cfg.max_tokens}"}],
    )
    result = runner.invoke(
        cli.app, ["hf-generate", "Q", "--run-id", "hf", "--max-tokens", "3"]
    )
    assert result.exit_code == 0 and result.stdout.strip() == "Q/hf/3"
    assert (
        runner.invoke(cli.app, ["train", "dpo", "--source-which", "bad"]).exit_code != 0
    )


def test_ui_logic():
    import subprocess

    subprocess.run(
        ["node", Path(__file__).with_name("posttrain_logic.cjs")], check=True
    )


@pytest.mark.parametrize("operation", ["generate", "hf", "merge"])
def test_active_request_blocks_training(client, corpus, monkeypatch, operation):
    """Hold an in-flight HTTP request until competing requests return."""
    pretrain(TrainConfig(max_steps=1), device="cpu")
    entered = threading.Event()
    finish = threading.Event()

    def hold():
        entered.set()
        assert finish.wait(10)

    def stream(*args):
        hold()
        yield {"id": 1, "text": "Q", "top": []}

    url, body = "/api/generate/stream", {"prompt": "Q"}
    if operation == "generate":
        monkeypatch.setattr(server, "generate", stream)
    elif operation == "hf":
        from types import SimpleNamespace

        path = Path("runs/hf-sft/adapter")
        path.mkdir(parents=True)
        MODEL.mkdir(parents=True)
        (path / "studio.json").write_text(json.dumps({"base": str(MODEL)}))
        (path / "adapter_model.safetensors").touch()
        (path / "adapter_config.json").touch()
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))
        monkeypatch.setattr(server, "hf_modules", lambda: None)
        monkeypatch.setattr(
            server, "load_hf_adapter", lambda cfg, device: (None, model)
        )
        monkeypatch.setattr(server, "chat_ids", lambda *args: [1])
        monkeypatch.setattr(server, "stream_hf", stream)
        url = HF_STREAM
    else:
        from small_llm.train_sft import sft

        sft(SFTConfig(run_id="low", lora={}, max_steps=1), device="cpu")
        merge = server.merge_adapter_run

        def held_merge(src, out):
            hold()
            return merge(src, out)

        monkeypatch.setattr(server, "merge_adapter_run", held_merge)
        url, body = "/api/lora/merge", MERGE

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(client.post, url, json=body)
        try:
            assert entered.wait(5)
            for kind in ("pretrain", "dpo"):
                assert (
                    client.post("/api/jobs/" + kind, json={"run_id": "new"}).status_code
                    == 409
                )
            assert client.post("/api/generate/stream", json={}).status_code == 409
        finally:
            finish.set()
        assert future.result().status_code == 200
    assert not server.gpu.locked()


KIT_STATUS = "/api/kit/status"
KIT_PREPARE = "/api/kit/prepare"


def test_kit_offline(client):
    from small_llm.data import dpo_pairs, grpo_problems, json_lines
    from small_llm.tokenizer import EOS, train_tokenizer
    from small_llm.train_grpo import reward
    from small_llm.train_sft import encode_chat

    runner = CliRunner()
    empty = client.get(KIT_STATUS).json()
    assert not empty["ready"] and not Path("data").exists()
    assert all(
        d["state"] == "missing" and d["count"] == 0 for d in empty["datasets"].values()
    )
    assert json.loads(runner.invoke(cli.app, ["kit", "status"]).stdout) == empty
    assert not Path("data").exists()
    report = client.post(KIT_PREPARE).json()
    assert report["ready"] and not Path("runs").exists()
    assert json.loads(runner.invoke(cli.app, ["kit", "prepare"]).stdout) == report
    tok = train_tokenizer([], 262)
    for kind, count in {"sft": 36, "dpo": 24, "grpo": 24}.items():
        path = Path(f"data/{kind}-kit.jsonl")
        rows = [row for _, row in json_lines(path)]
        assert len(rows) == count
        assert report["datasets"][kind] == {
            "path": str(path),
            "state": "ready",
            "count": count,
            "expected_count": count,
            "samples": rows[:2],
            "error": None,
        }
        assert len(list(json_lines(prepare(f"{kind}-demo")))) == 4
        if kind == "sft":
            for row in rows:
                messages = row["messages"]
                assert [m["role"] for m in messages] == ["user", "assistant"]
                _, labels = encode_chat(tok, messages, 512)
                assert labels[labels != -100].tolist() == [
                    *tok.encode(messages[1]["content"]).ids,
                    EOS,
                ]
        elif kind == "dpo":
            assert len(dpo_pairs(path, tok, 512)) == count
        else:
            assert len(grpo_problems(path, tok, 512, 12)) == count
            for row in rows:
                answer = row["answer"]
                assert "数字だけ" in row["prompt"] and answer.isdecimal()
                wide = answer.translate(
                    str.maketrans("0123456789", "０１２３４５６７８９")
                )
                assert reward(answer, answer) == reward(f" {wide} ", answer) == 1
                assert (
                    reward(str(int(answer) + 1), answer)
                    == reward(answer + "です", answer)
                    == 0
                )
    path = Path("data/sft-kit.jsonl")
    custom = path.read_text().replace("おはよう", "Hello")
    path.write_text(custom)
    stamp = path.stat().st_mtime_ns
    assert client.post(KIT_PREPARE, json={"force": False}).json()["ready"]
    assert path.read_text() == custom and path.stat().st_mtime_ns == stamp
    assert client.post(KIT_PREPARE, json={"force": True}).json() == report


@pytest.mark.parametrize(
    "bad", [b"{", b"\xff", b"[]", b'{"messages":null}', b'{"messages":[{},{}]}', b""]
)
def test_kit_recovery(client, bad):
    Path("data").mkdir()
    path = Path("data/sft-kit.jsonl")
    path.write_bytes(bad)
    report = client.get(KIT_STATUS).json()
    invalid = report["datasets"]["sft"]
    assert (
        invalid["state"] == "invalid"
        and invalid["count"] is None
        and not invalid["samples"]
    )
    if bad:
        assert invalid["error"]["line"] == 1
    runner = CliRunner()
    check = runner.invoke(cli.app, ["kit", "status"])
    assert check.exit_code == 0 and json.loads(check.stdout) == report
    assert client.post(KIT_PREPARE).status_code == 409
    conflict = runner.invoke(cli.app, ["kit", "prepare"])
    assert conflict.exit_code != 0 and "--force" in conflict.stderr
    assert path.read_bytes() == bad and list(path.parent.iterdir()) == [path]
    restored = runner.invoke(cli.app, ["kit", "prepare", "--force"])
    assert restored.exit_code == 0 and json.loads(restored.stdout)["ready"]


def test_kit_paths(client):
    for body in [
        {"path": "../bad"},
        {"path": str(Path("data").absolute())},
        {"force": 1},
        {"force": "true"},
    ]:
        assert client.post(KIT_PREPARE, json=body).status_code == 422
    root = Path("data")
    other = Path("other")
    other.mkdir()
    root.symlink_to(other)
    assert client.post(KIT_PREPARE, json={"force": True}).status_code == 422
    assert not list(other.iterdir())
    root.unlink()
    root.mkdir()
    target = root / "grpo-kit.jsonl"
    for dest in [root / "local", other / "out", other / "broken"]:
        if dest.name != "broken":
            dest.write_text("keep")
        target.symlink_to(dest.absolute())
        assert client.get(KIT_STATUS).json()["datasets"]["grpo"]["state"] == "unsafe"
        assert client.post(KIT_PREPARE, json={"force": True}).status_code == 422
        assert not (root / "sft-kit.jsonl").exists()
        if dest.exists():
            assert dest.read_text() == "keep"
        target.unlink()
    os.mkfifo(target)
    assert client.post(KIT_PREPARE, json={"force": True}).status_code == 422


def test_kit_partial_publish(client, monkeypatch):
    link = os.link

    def fail_second(src, dst, **kwargs):
        if dst == "dpo-kit.jsonl":
            raise OSError("disk full")
        link(src, dst, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", fail_second)
        assert client.post(KIT_PREPARE).status_code == 500
    assert list(Path("data").iterdir()) == [Path("data/sft-kit.jsonl")]
    assert client.get(KIT_STATUS).json()["datasets"]["sft"]["state"] == "ready"
    assert client.post(KIT_PREPARE).json()["ready"]


def test_kit_pipeline(client, corpus, monkeypatch):
    from small_llm.config import PRESETS

    monkeypatch.setitem(
        PRESETS, "nano", PRESETS["nano"].model_copy(update={"context_len": 128})
    )
    pretrain(TrainConfig(max_steps=1), device="cpu")
    assert client.post(KIT_PREPARE).json()["ready"]
    source = "pretrain"
    for kind in ("sft", "dpo", "grpo"):
        monkeypatch.setattr(f"small_llm.train_{kind}.device_name", lambda: "cpu")
        body = {
            "run_id": f"kit-{kind}",
            "dataset": f"data/{kind}-kit.jsonl",
            "source": source,
            "max_steps": 1,
            "batch_size": 1,
        }
        if kind != "sft":
            body.update(reference=source, reference_which="latest")
        if kind == "grpo":
            body.update(max_new_tokens=12)
        wait(client, client.post(f"/api/jobs/{kind}", json=body))
        source = body["run_id"]
        assert client.get(f"/api/runs/{source}/metrics").json()
    models = client.get("/api/checkpoints").json()
    assert len(models) == 8 and all(m["mtime_ms"] > 0 for m in models)
    for run in ("pretrain", source):
        response = client.post(
            "/api/generate/stream",
            json={"run_id": run, "prompt": "8＋9は？", "chat": True, "max_tokens": 2},
        )
        assert response.text.endswith(server.event("done", {}))


def test_kit_concurrent_create(client, monkeypatch):
    link = os.link
    path = Path("data/sft-kit.jsonl")

    def competing_writer(src, dst, **kwargs):
        path.write_text("another writer")
        link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", competing_writer)
    assert client.post(KIT_PREPARE).status_code == 500
    assert path.read_text() == "another writer"
    assert list(path.parent.iterdir()) == [path]


def test_kit_unreadable(client, monkeypatch):
    assert client.post(KIT_PREPARE).json()["ready"]
    original = os.open

    def deny(name, *args, **kwargs):
        if name == "dpo-kit.jsonl":
            raise PermissionError("denied")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny)
    status = client.get(KIT_STATUS).json()
    assert not status["ready"]
    assert status["datasets"]["dpo"]["state"] == "unreadable"
    assert client.post(KIT_PREPARE, json={"force": True}).status_code == 500


@pytest.mark.parametrize(
    "kind,changes",
    [
        ("dpo", {"chosen": "A", "rejected": "A"}),
        ("dpo", {"prompt": "<|assistant|>"}),
        ("grpo", {"answer": 2}),
        ("grpo", {"answer": "2です"}),
        ("grpo", {"prompt": " "}),
    ],
)
def test_kit_invalid_row(client, kind, changes):
    assert client.post(KIT_PREPARE).json()["ready"]
    path = Path(f"data/{kind}-kit.jsonl")
    rows = path.read_text().splitlines()
    rows[2] = json.dumps(json.loads(rows[2]) | changes)
    path.write_text("\n".join(rows))
    data = client.get(KIT_STATUS).json()["datasets"][kind]
    assert data["state"] == "invalid" and data["samples"] == []
    assert data["error"] == {"code": "schema", "line": 3}
    assert client.post(KIT_PREPARE).status_code == 409
