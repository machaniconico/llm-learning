import json
from threading import Event

import pytest
import torch
from fastapi.testclient import TestClient

from small_llm import server
from small_llm import train_pretrain as training
from small_llm.config import (
    DPOConfig,
    GenerateConfig,
    GRPOConfig,
    LoRAConfig,
    SFTConfig,
    TrainConfig,
    preset_config,
)
from small_llm.data import prepare
from small_llm.generate import generate
from small_llm.lora import (
    adapter_weights,
    apply_lora,
    load_adapter,
    merge_adapter_run,
    merge_lora,
)
from small_llm.model import Transformer
from small_llm.train_dpo import dpo
from small_llm.train_grpo import grpo
from small_llm.train_pretrain import checkpoint, load_model, pretrain, read_state
from small_llm.train_sft import sft


@pytest.mark.parametrize(
    "bad",
    [
        {"rank": 0},
        {"alpha": 0},
        {"alpha": -1},
        {"alpha": float("nan")},
        {"dropout": -0.1},
        {"dropout": 1},
        {"targets": []},
        {"targets": ["bad"]},
        {"targets": ["attn.out"] * 2},
    ],
)
def test_invalid_lora(bad):
    with pytest.raises(ValueError):
        LoRAConfig(**bad)


@pytest.mark.parametrize("rank", [1, 32])
def test_frozen_base_and_merge(corpus, rank):
    model = Transformer(preset_config("nano", 262))
    base = [(p, p.detach().clone()) for p in model.parameters()]
    ids = torch.tensor([[1, 2, 3, 4]])
    initial = model(ids).detach()
    with pytest.raises(ValueError, match="rank"):
        apply_lora(model, LoRAConfig(rank=33))
    apply_lora(model, LoRAConfig(rank=rank))
    assert torch.equal(initial, model(ids))
    old = {k: v.clone() for k, v in adapter_weights(model).items()}
    optimizer = training.optimizer_for(model, 0.001)
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {
        id(p) for p in model.parameters() if p.requires_grad
    }
    model(ids).square().mean().backward()
    optimizer.step()
    assert all(torch.equal(p, v) and not p.requires_grad for p, v in base)
    assert any(not torch.equal(old[k], v) for k, v in adapter_weights(model).items())
    expected = model(ids)
    merge_lora(model)
    assert model.embed.weight is model.head.weight
    torch.testing.assert_close(model(ids), expected, atol=1e-6, rtol=1e-5)


@pytest.fixture
def base(corpus):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    return corpus


def test_adapter_roundtrip(base, monkeypatch):
    cfg = SFTConfig(lora=LoRAConfig(), max_steps=1)
    ids = torch.tensor([[1, 3, 4]])
    captured = []
    original = training.save

    def capture(path, state):
        captured.append(state)
        original(path, state)

    monkeypatch.setattr(training, "save", capture)
    sft(cfg, device="cpu")
    path = checkpoint("sft", "adapter")
    assert not checkpoint("sft").exists()
    assert all(k.endswith((".A", ".B")) for k in read_state(path)["model"])
    loaded = load_adapter(path)
    for k, v in adapter_weights(loaded).items():
        assert torch.equal(v, captured[0]["model"][k])
    expected = loaded(ids)
    merged = merge_adapter_run("sft", "merged")
    assert read_state(merged)["artifact_kind"] == "lora_merged"
    model = load_model(merged, base, "cpu")
    assert model.head.weight is model.embed.weight
    torch.testing.assert_close(model(ids), expected, atol=1e-6, rtol=1e-5)
    list(generate(model, base, [1], GenerateConfig(max_tokens=2)))
    with pytest.raises(ValueError, match="exists"):
        merge_adapter_run("sft", "merged")
    with pytest.raises(ValueError, match="artifact"):
        sft(SFTConfig(run_id="merged", resume=True), device="cpu")
    plain = SFTConfig(run_id="plain", source="merged", max_steps=1)
    sft(plain, device="cpu")
    assert "lora" not in read_state(checkpoint("plain"))["train_config"]
    sft(plain.model_copy(update={"max_steps": 2, "resume": True}), device="cpu")
    assert read_state(checkpoint("plain"))["step"] == 2


def test_bad_adapter(base):
    path = checkpoint("sft", "adapter")
    with pytest.raises(FileNotFoundError):
        load_adapter(path)
    sft(SFTConfig(lora=LoRAConfig(), max_steps=1), device="cpu")
    data = path.read_bytes()
    original = checkpoint("pretrain").read_bytes()
    for field in (
        "format_version",
        "model",
        "tokenizer",
        "shape",
        "base",
        "missing",
        "broken",
    ):
        state = torch.load(path, weights_only=True)
        if field == "shape":
            state["model"][next(iter(state["model"]))] = torch.ones(1)
        elif field == "missing":
            state["model"].popitem()
        elif field == "base":
            state["identities"]["source"] = "changed"
        else:
            state[field] = "invalid"
        if field == "broken":
            path.write_bytes(b"bad")
        else:
            torch.save(state, path)
        with pytest.raises(ValueError):
            merge_adapter_run("sft", "invalid")
        assert not checkpoint("invalid").exists()
        assert checkpoint("pretrain").read_bytes() == original
        path.write_bytes(data)


@pytest.fixture(params=["sft", "dpo", "grpo"])
def method(base, request):
    kwargs = {
        "source": "pretrain",
        "batch_size": 1,
        "eval_interval": 1,
        "max_steps": 2,
        "warmup": 1,
    }
    if request.param == "sft":
        return sft, SFTConfig(**kwargs, lora=LoRAConfig(dropout=0.1)), "adapter"
    prepare(request.param + "-demo")
    if request.param == "dpo":
        return (
            dpo,
            DPOConfig(**kwargs, reference="pretrain", reference_which="best"),
            "latest",
        )
    return grpo, GRPOConfig(**kwargs, group_size=2, max_new_tokens=2), "latest"


def test_resume_identical(method, monkeypatch):
    run, cfg, which = method
    run(cfg, device="cpu")
    full = checkpoint(cfg.run_id, which)
    stop = Event()
    original = training.save

    def interrupt(path, state):
        original(path, state)
        stop.set()

    split = cfg.model_copy(update={"run_id": "split"})
    path = checkpoint("split", which)
    with monkeypatch.context() as patch:
        patch.setattr(training, "save", interrupt)
        run(split, stop, "cpu")
    assert read_state(path)["step"] == 1
    log = path.with_name("metrics.jsonl")
    with log.open("ab") as f:
        f.write(b'{"extra":0}\n{"step":')
    run(split.model_copy(update={"resume": True}), device="cpu")

    def history(p):
        return [
            (row["step"], row["lr"])
            for row in map(
                json.loads, p.with_name("metrics.jsonl").read_text().splitlines()
            )
        ]

    assert history(full) == history(path) and len(history(path)) == 2
    expected, actual = read_state(full), read_state(path)
    assert expected["step"] == actual["step"] == 2
    assert torch.equal(expected["rng"], actual["rng"])
    assert all(torch.equal(v, actual["model"][k]) for k, v in expected["model"].items())


def test_resume_guards(method):
    run, cfg, which = method
    stop = Event()
    stop.set()
    path = checkpoint(cfg.run_id, which)
    run(cfg, stop, "cpu")
    assert not path.exists()
    run(cfg, device="cpu")
    log = path.with_name("metrics.jsonl")
    resume = cfg.model_copy(update={"resume": True})
    original = log.read_bytes()
    for case in ["short", "lr", "dataset", "source", "reference", "kind"]:
        before = original[:-1] if case == "short" else original + b"extra"
        log.write_bytes(before)
        changed = resume
        if case == "lr":
            changed = resume.model_copy(update={"lr": 0.12})
        if case == "reference" and not isinstance(cfg, DPOConfig):
            continue
        target = {
            "dataset": cfg.dataset,
            "source": checkpoint("pretrain"),
            "reference": checkpoint("pretrain", "best"),
        }.get(case, path)
        contents = target.read_bytes()
        if case == "dataset":
            target.write_bytes(contents.rstrip() + b" \n")
        if case in ("source", "reference", "kind"):
            state = torch.load(target, weights_only=True)
            state["artifact_kind"] = "invalid"
            torch.save(state, target)
        with pytest.raises(ValueError, match="resume"):
            run(changed, device="cpu")
        assert log.read_bytes() == before
        target.write_bytes(contents)


def test_failures_preserve_checkpoint(method, monkeypatch):
    run, cfg, which = method
    run(cfg.model_copy(update={"max_steps": 1}), device="cpu")
    path = checkpoint(cfg.run_id, which)
    original = path.read_bytes()
    resume = cfg.model_copy(update={"resume": True})

    def disk(state, tmp):
        tmp.write_bytes(b"incomplete")
        raise OSError("disk")

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("simulated")

    def bad_grad(loss, *args, **kwargs):
        torch.autograd.backward(loss, torch.full_like(loss, float("inf")))

    forward = Transformer.forward

    def nan_logits(self, *args, **kwargs):
        logits = forward(self, *args, **kwargs)
        return logits * float("nan") if torch.is_grad_enabled() else logits

    for obj, name, fn, error in [
        (torch, "save", disk, OSError),
        (torch.optim.AdamW, "step", oom, torch.cuda.OutOfMemoryError),
        (torch.Tensor, "backward", bad_grad, RuntimeError),
        (Transformer, "forward", nan_logits, ValueError),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, name, fn)
            with pytest.raises(error):
                run(resume, device="cpu")
        assert not path.with_suffix(".tmp").exists()
        assert path.read_bytes() == original and read_state(path)["step"] == 1


def test_posttraining_chain(base):
    sft(SFTConfig(lora=LoRAConfig(), max_steps=1), device="cpu")
    merge_adapter_run("sft", "merged")
    dpo(
        DPOConfig(source="merged", dataset=prepare("dpo-demo"), max_steps=1),
        device="cpu",
    )
    grpo(
        GRPOConfig(
            source="dpo",
            source_which="best",
            reference="merged",
            dataset=prepare("grpo-demo"),
            batch_size=1,
            group_size=2,
            max_new_tokens=2,
            max_steps=1,
        ),
        device="cpu",
    )
    for run in ("dpo", "grpo"):
        for which in ("latest", "best"):
            path = checkpoint(run, which)
            assert read_state(path)["artifact_kind"] == run
            model = load_model(path, base, "cpu")
            assert model.embed.weight is model.head.weight
            list(generate(model, base, [1], GenerateConfig(max_tokens=2)))


def test_stop_before_first_evaluation(method, monkeypatch):
    run, cfg, which = method
    cfg = cfg.model_copy(update={"eval_interval": 2})
    stop = Event()
    original = torch.optim.AdamW.step

    def interrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        stop.set()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, "step", interrupt)
        run(cfg, stop, "cpu")
    path = checkpoint(cfg.run_id, which)
    assert read_state(path)["step"] == 1
    assert not checkpoint(cfg.run_id, "best").exists()
    run(cfg.model_copy(update={"resume": True}), device="cpu")
    assert read_state(path)["step"] == 2


def test_adapter_summary(base):
    client = TestClient(server.app)
    url = "/api/lora/adapters/summary"
    assert client.get(url).json() == []
    lora = LoRAConfig(rank=2, alpha=4, dropout=0.1, targets=("attn.qkv",))
    sft(SFTConfig(lora=lora, max_steps=1), device="cpu")
    path = checkpoint("sft", "adapter")
    (path.parent / "metrics.jsonl").write_text(
        '{"loss":3,"val_loss":2}\nbad\n{"loss":1,"val_loss":3}\n'
    )
    (path.parent / "run_config.json").write_text("broken")
    assert client.get("/api/lora/adapters").json() == ["sft"]
    assert client.get(url).json() == [
        dict(
            run_id="sft",
            **lora.model_dump(mode="json"),
            base_source="pretrain",
            adapter_bytes=path.stat().st_size,
            param_count=sum(v.numel() for v in read_state(path)["model"].values()),
            final_loss=1,
            best_val_loss=2,
        )
    ]


def test_damaged_adapter_summary(corpus):
    path = checkpoint("broken", "adapter")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad")
    (path.parent / "run_config.json").write_text("{")
    external = path.parent.parent / "other.jsonl"
    external.write_text('{"loss":99}\n')
    (path.parent / "metrics.jsonl").symlink_to(external.absolute())
    path.parent.with_name("link").symlink_to(path.parent.absolute())
    rows = TestClient(server.app).get("/api/lora/adapters/summary").json()
    assert len(rows) == 1
    row = rows[0]
    assert row.pop("run_id") == "broken"
    assert row.pop("adapter_bytes") == 3
    assert all(value is None for value in row.values())
