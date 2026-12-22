import json
import math
from pathlib import Path
from threading import Event

import pytest
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from small_llm import train_pretrain as training
from small_llm.config import DATA, RUNS, SFTConfig, TrainConfig
from small_llm.data import Batches
from small_llm.tokenizer import EOS, PAD
from small_llm.train_pretrain import checkpoint, lr_at, pretrain, read_state
from small_llm.train_sft import encode_chat, examples, sft


def records(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (RUNS / name / "metrics.jsonl").read_text().splitlines()
    ]


@pytest.mark.parametrize("warmup,compile", [(0, False), (1, True)])
def test_pretrain_optimizer_step_boundaries(
    corpus: Tokenizer, warmup: int, compile: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = torch.compile
    monkeypatch.setattr(torch, "compile", lambda m: original(m, backend="eager"))
    cfg = TrainConfig(
        max_steps=15, lr=0.01, grad_accum=2, warmup=warmup, compile=compile
    )
    pretrain(cfg, device="cpu")
    rows = records(cfg.run_id)
    assert len(rows) == 15
    assert [r["lr"] for r in rows] == pytest.approx(
        [lr_at(i, 0.01, warmup, 15) for i in range(1, 16)]
    )
    assert rows[0]["lr"] == 0.01 and rows[-1]["lr"] == pytest.approx(0.001)
    losses = [r["loss"] for r in rows]
    assert all(map(math.isfinite, losses)) and sum(losses[-3:]) < sum(losses[:3])
    state = read_state(checkpoint(cfg.run_id))
    assert all(p["step"].item() == 15 for p in state["optimizer"]["state"].values())
    assert checkpoint(cfg.run_id, "best").exists()


def test_pretrain_restarts_after_crash_before_first_checkpoint(
    corpus: Tokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = TrainConfig(max_steps=2, eval_interval=2)

    def crash_before_save(path: Path, state: dict) -> None:
        raise RuntimeError("interrupted before checkpoint save")

    with monkeypatch.context() as patch:
        patch.setattr(training, "save", crash_before_save)
        with pytest.raises(RuntimeError, match="interrupted before checkpoint save"):
            pretrain(cfg, device="cpu")

    latest = checkpoint(cfg.run_id)
    assert not latest.exists()
    assert [r["step"] for r in records(cfg.run_id)] == [1, 2]
    metrics = latest.with_name("metrics.jsonl")
    with metrics.open("ab") as log:
        log.write(b'{"step":')

    pretrain(cfg, device="cpu")
    assert [r["step"] for r in records(cfg.run_id)] == [1, 2]
    assert read_state(latest)["step"] == 2

    before = metrics.read_bytes()
    with pytest.raises(ValueError, match="run exists"):
        pretrain(cfg, device="cpu")
    assert metrics.read_bytes() == before


def test_pretrain_resume_matches_uninterrupted(
    corpus: Tokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = TrainConfig(
        run_id="full", max_steps=6, eval_interval=3, warmup=1, grad_accum=2
    )
    seen = []
    original = Batches.__call__

    def track(self: Batches, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = original(self, size)
        if Path(self.ids.filename).name == "train.bin":
            seen.append(pair[0].clone())
        return pair

    monkeypatch.setattr(Batches, "__call__", track)
    pretrain(cfg, device="cpu")
    assert len(seen) == 12
    stop = Event()
    save = training.save

    def interrupt(path: Path, state: dict) -> None:
        save(path, state)
        if state["step"] == 3:
            stop.set()

    monkeypatch.setattr(training, "save", interrupt)
    split = cfg.model_copy(update={"run_id": "split"})
    pretrain(split, stop, "cpu")
    assert read_state(checkpoint("split"))["step"] == 3
    with (RUNS / "split/metrics.jsonl").open("a") as f:
        f.write('{"step":4}\n')
    resume = split.model_copy(update={"resume": True})
    pretrain(resume, device="cpu")
    assert len(seen) == 24 and all(
        torch.equal(a, b) for a, b in zip(seen[:12], seen[12:])
    )
    assert [r["step"] for r in records("split")] == list(range(1, 7))
    assert [r["lr"] for r in records("split")] == [r["lr"] for r in records("full")]
    full, other = (read_state(checkpoint(name)) for name in ("full", "split"))
    assert all(torch.equal(v, other["model"][k]) for k, v in full["model"].items())
    checkpoint("split").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checkpoint"):
        pretrain(resume, device="cpu")


def test_sft_loss_mask_after_shift(corpus: Tokenizer) -> None:
    messages = [
        {"role": r, "content": t}
        for r, t in zip(
            ["system", "user", "assistant", "user", "assistant"],
            ["s", "q", "ab", "x", "c"],
        )
    ]
    pairs = [encode_chat(corpus, messages[:n], 20) for n in (3, 5)]
    x, y = (torch.stack(z) for z in zip(*pairs))
    targets = torch.full_like(y, -100)
    targets[:, 5:8] = torch.tensor([*corpus.encode("ab").ids, EOS])
    targets[1, 11:13] = torch.tensor([*corpus.encode("c").ids, EOS])
    assert torch.equal(y, targets) and (y[x == PAD] == -100).all()
    logits = torch.randn(2, 20, 262)
    keep = targets != -100
    expected = (
        -logits.log_softmax(-1)[keep].gather(1, targets[keep].unsqueeze(1)).mean()
    )
    torch.testing.assert_close(
        F.cross_entropy(logits.flatten(0, 1), y.flatten()), expected
    )


def test_sft_rejects_invalid_training_input(corpus: Tokenizer) -> None:
    path = DATA / "bad.jsonl"
    path.write_text('{"messages":[]}\n{')
    with pytest.raises(ValueError, match="line 2"):
        examples(path, corpus, 5)
    long = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "z" * 100},
                {"role": "assistant", "content": "a"},
            ]
        }
    )
    path.write_text(long + "\n")
    with pytest.raises(ValueError, match="no supervised"):
        examples(path, corpus, 5)
    with path.open("a") as f:
        f.write('{"messages":[{"role":"assistant","content":"a"}]}\n')
    assert len(examples(path, corpus, 5)) == 1
    pretrain(TrainConfig(max_steps=1), device="cpu")
    file = checkpoint("pretrain")
    for field in ("n_layers", "vocab_size"):
        state = read_state(checkpoint("pretrain", "best"))
        state["model_config"][field] += 1
        torch.save(state, file)
        with pytest.raises(ValueError, match="checkpoint"):
            sft(SFTConfig(max_steps=1), device="cpu")
