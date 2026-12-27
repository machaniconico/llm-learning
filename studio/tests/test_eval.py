import json
import math
from pathlib import Path

import pytest
import torch
from test_export_api import client
from typer.testing import CliRunner

from small_llm import evaluation as ev
from small_llm import server
from small_llm.cli import app
from small_llm.config import DATA, ExportConfig, TrainConfig
from small_llm.data import write_split
from small_llm.export import export_model
from small_llm.tokenizer import EOS, TOKENIZER, fingerprint
from small_llm.train_pretrain import checkpoint, pretrain, read_state, save

VAL = DATA / "val.bin"
DPO = DATA / "dpo-demo.jsonl"
GRPO = DATA / "grpo-demo.jsonl"
PAIR = {"prompt": "a", "chosen": "b", "rejected": "c"}
QUESTION = {"prompt": "1+1", "answer": "2"}


def rows(path, *items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


@pytest.fixture
def trained(corpus, monkeypatch):
    monkeypatch.setattr(ev, "device_name", lambda: "cpu")
    pretrain(TrainConfig(max_steps=1), device="cpu")
    rows(DPO, PAIR)
    rows(GRPO, QUESTION)
    return corpus


def post(**body):
    return client.post("/api/eval", json=body)


def score(**kwargs):
    response = post(run_id="pretrain", **kwargs)
    assert response.status_code == 200, response.text
    return response.json()["metrics"]


def cli(*args):
    return CliRunner().invoke(app, ["eval", *args])


def test_repeat(trained):
    result = post(run_id="pretrain").json()
    assert result == post(run_id="pretrain").json()
    assert (
        result
        == json.loads(cli().stdout)
        == json.loads(cli("--run-id", "pretrain").stdout)
    )
    assert result["model"]["step"] == 1
    assert result["model"]["tokenizer"] == fingerprint(trained)
    assert result["device"] == "cpu" and result["val_batches"] == 4
    for metric in result["metrics"].values():
        assert metric["status"] == "ok" and len(metric["sha256"]) == 64
    assert score(val_batches=1)["perplexity"]["tokens"] == 32
    assert score(val_batches=32)["perplexity"]["batches"] == 11
    best = post(run_id="pretrain", which="best", val_batches=2)
    assert best.status_code == 200
    assert best.json() == json.loads(
        cli("--which", "best", "--val-batches", "2").stdout
    )


def test_known(trained, monkeypatch):
    write_split(VAL, [list(range(70))], fingerprint(trained))
    windows = []

    def loss(model, batch, device):
        assert torch.is_inference_mode_enabled() and not model.training
        x, y = batch
        assert torch.equal(x + 1, y)
        windows.append(x.tolist())
        return torch.tensor(len(windows) * 2.0)

    monkeypatch.setattr(ev, "batch_loss", loss)
    rows(DATA / "dpo-kit.jsonl", PAIR, PAIR, PAIR)
    values = iter([(-1, -5), (-3, -2), (-1, -1)])

    def logps(model, x, y):
        assert (y == EOS).sum() == 2 and (y == -100).any()
        return torch.tensor(next(values))[:, None] * (y != -100)

    monkeypatch.setattr(ev, "token_logps", logps)
    rows(GRPO, *({"prompt": str(i), "answer": "2"} for i in range(6)))
    answers = iter([" ２ ", "2.", "", "2", "3", "2"])

    def generate(model, prompt, cfg, *, greedy, check_finite):
        assert greedy and check_finite and cfg.max_tokens == 16
        return [(n, []) for n in [*trained.encode(next(answers)).ids, EOS]]

    monkeypatch.setattr(ev, "generate_ids", generate)
    metrics = score()
    p, d, g = (metrics[n] for n in ("perplexity", "dpo", "grpo"))
    assert windows == [[list(range(32))], [list(range(32, 64))]]
    assert (
        p["batches"],
        p["tokens"],
        p["window"],
        p["val_loss"],
        p["perplexity"],
        p["capped"],
    ) == (2, 64, 32, 3, math.exp(3), False)
    assert (d["total"], d["wins"], d["win_rate"], d["mean_margin"]) == (3, 1, 1 / 3, 2)
    assert (g["total"], g["correct"], g["accuracy"]) == (6, 3, 0.5)
    assert [r["prompt"] for r in g["examples"]] == list("01234")
    assert [r["correct"] for r in g["examples"]] == [True, False, False, True, False]


def test_window_cap_and_version(trained):
    path = checkpoint("pretrain")
    state = read_state(path)
    state["model_config"]["context_len"] = 1024
    save(path, state)
    DPO.unlink()
    GRPO.unlink()
    data = [1] * 1025
    write_split(VAL, [data], fingerprint(trained))
    first = score(val_batches=1)["perplexity"]
    assert first["window"] == first["tokens"] == 512
    data[513] = 2
    write_split(VAL, [data], fingerprint(trained))
    assert score(val_batches=1)["perplexity"] == first
    data[512] = 2
    write_split(VAL, [data], fingerprint(trained))
    assert score(val_batches=1)["perplexity"]["sha256"] != first["sha256"]


def test_numbers(trained, monkeypatch):
    monkeypatch.setattr(ev, "batch_loss", lambda *_: torch.tensor(81.0))
    p = score()["perplexity"]
    assert p["capped"] and p["perplexity"] == math.exp(80)
    monkeypatch.setattr(ev, "batch_loss", lambda *_: torch.tensor(float("nan")))
    monkeypatch.setattr(ev, "token_logps", lambda *_: torch.full((2, 32), -torch.inf))
    monkeypatch.setattr(
        ev.Transformer, "forward", lambda *_: torch.full((1, 1, 262), torch.inf)
    )
    assert all(m["reason"]["code"] == "non_finite" for m in score().values())


def test_validation(trained):
    for body in [
        {},
        {"run_id": "pretrain", "export_name": "x"},
        {"export_name": "x", "which": "best"},
        {"run_id": "../x"},
        {"export_name": "/x"},
        {"run_id": ""},
        {"run_id": "x", "which": "adapter"},
        {"run_id": "x", "file": "x"},
        *(
            {"run_id": "pretrain", "val_batches": v}
            for v in [0, 33, True, 1.0, None, "1"]
        ),
    ]:
        assert post(**body).status_code == 422
    for args in [
        ("--export-name", "x", "--run-id", "pretrain"),
        ("--which", "latest", "--export-name", "x"),
        ("--run-id", "../x"),
        ("--export-name", "../x"),
        ("--val-batches", "33"),
    ]:
        result = cli(*args)
        assert result.exit_code and result.stderr and not result.stdout
    with server.gpu_slot():
        assert post(run_id="pretrain").status_code == 409
    for failure in (OSError, RuntimeError):
        with pytest.MonkeyPatch.context() as patch:

            def fail(*args, failure=failure):
                raise failure("secret")

            patch.setattr(ev, "batch_loss", fail)
            response = post(run_id="pretrain")
            assert response.status_code == 500 and "secret" not in response.text
        score()


def test_data(trained):
    for count in [0, 32]:
        write_split(VAL, [[1] * count], fingerprint(trained))
        assert score()["perplexity"]["reason"]["code"] == "too_short"
    write_split(VAL, [[262] * 33], fingerprint(trained))
    assert score()["perplexity"]["reason"]["code"] == "invalid_token"
    write_split(VAL, [[1] * 33], "different")
    assert score()["perplexity"]["reason"]["code"] == "tokenizer_mismatch"
    write_split(VAL, [[1] * 33], fingerprint(trained))
    VAL.write_bytes(b"")
    assert score()["perplexity"]["reason"]["code"] == "corrupt"
    VAL.with_suffix(".json").write_text("[]")
    assert score()["perplexity"]["reason"]["code"] == "corrupt"
    VAL.with_suffix(".json").unlink()
    assert score()["perplexity"]["reason"]["code"] == "missing"
    for name, item in [("dpo", PAIR), ("grpo", QUESTION)]:
        path = DATA / f"{name}-kit.jsonl"
        path.write_text("")
        assert score()[name]["reason"]["code"] == "empty"
        for text in ["{", "{}", json.dumps(item | {"prompt": "x" * 40})]:
            path.write_text(text)
            assert score()[name]["reason"]["code"] == "invalid"
        path.unlink()
        assert score()[name]["total"] == 1
    DPO.unlink()
    GRPO.unlink()
    assert all(m["reason"]["code"] == "missing" for m in score().values())


@pytest.mark.parametrize(
    ("metric", "item", "field"),
    [("dpo", PAIR, "chosen"), ("grpo", QUESTION, "prompt"), ("grpo", QUESTION, "answer")],
)
def test_isolated_surrogate_skips_only_affected_metric(trained, metric, item, field):
    path = DATA / f"{metric}-kit.jsonl"
    rows(path, item, item | {field: "\ud800"})

    metrics = score()
    invalid = metrics[metric]
    assert invalid["file"] == str(path)
    assert invalid["status"] == "skipped"
    assert invalid["reason"]["code"] == "invalid"
    assert all(
        result["status"] == "ok" for name, result in metrics.items() if name != metric
    )


def export(fmt="checkpoint", precision="int8"):
    return export_model(
        ExportConfig(
            run_id="pretrain", export_name="test", format=fmt, precision=precision
        )
    )


def test_int8(trained):
    folder = Path(export()["path"])
    checkpoint("pretrain").parent.rename("removed")
    TOKENIZER.unlink()
    VAL.unlink()
    data = post(export_name="test").json()
    assert data == json.loads(cli("--export-name", "test").stdout)
    assert data["model"]["precision"] == "int8"
    assert data["metrics"]["perplexity"]["reason"]["code"] == "missing"
    assert all(data["metrics"][n]["total"] == 1 for n in ("dpo", "grpo"))
    tok = folder / "tokenizer.json"
    tok.rename("original")
    tok.symlink_to(Path("original").absolute())
    assert post(export_name="test").status_code == 422
    tok.unlink()
    Path("original").rename(tok)
    manifest = folder / "manifest.json"
    original = manifest.read_text()
    changed = json.loads(original)
    changed["model"]["context_len"] *= 2
    manifest.write_text(json.dumps(changed))
    assert post(export_name="test").status_code == 422
    manifest.write_text(original)
    weights = folder / "model.int8.pt"
    weights.write_bytes(bytes(weights.stat().st_size))
    assert post(export_name="test").status_code == 422


@pytest.mark.parametrize("fmt", ["gguf", "hf"])
def test_format(trained, fmt):
    export(fmt, "f16")
    response = post(export_name="test")
    assert response.status_code == 422 and "Studio INT8" in response.text


def test_bad_model(trained):
    assert (
        post(run_id="absent").status_code
        == post(export_name="absent").status_code
        == 404
    )
    path = checkpoint("pretrain")
    state = read_state(path)
    for change in [
        {"tokenizer": "x"},
        {"model": {}},
        {"step": True},
        {"artifact_kind": "lora"},
    ]:
        save(path, state | change)
        assert post(run_id="pretrain").status_code == 422
    path.write_bytes(b"")
    assert post(run_id="pretrain").status_code == 422
    assert cli().exit_code


@pytest.mark.parametrize(
    "path",
    [
        TOKENIZER,
        DATA,
        VAL,
        VAL.with_suffix(".json"),
        DPO,
        GRPO,
        DATA / "dpo-kit.jsonl",
        checkpoint("pretrain"),
        checkpoint("pretrain").parent,
    ],
)
def test_symlink(trained, path):
    target = path.with_name("backup")
    if path.exists():
        path.rename(target)
    path.symlink_to(target.name)
    assert post(run_id="pretrain").status_code == 422
    assert cli().exit_code
