import json
from itertools import cycle

import pytest
import torch

from small_llm import train_grpo as tg
from small_llm.config import DATA, GRPOConfig, TrainConfig
from small_llm.data import grpo_problems, prepare, split_rows
from small_llm.tokenizer import EOS
from small_llm.train_pretrain import checkpoint, pretrain, read_state


@pytest.mark.parametrize(
    "field,good,bad",
    [
        ("group_size", [2, 8], [1, 9]),
        ("max_new_tokens", [1, 128], [0, 129]),
        ("clip_eps", [0.01, 0.99], [0, 1]),
        ("kl_beta", [0, 1], [-1, float("inf")]),
        ("policy_updates", [1, 2], [0, -1]),
    ],
)
def test_grpo_ranges(field, good, bad):
    for value in good:
        assert getattr(GRPOConfig(**{field: value}), field) == value
    for value in bad:
        with pytest.raises(ValueError):
            GRPOConfig(**{field: value})


def test_problems(corpus):
    assert len(grpo_problems(prepare("grpo-demo"), corpus, 32, 1)) == 4
    path = DATA / "problem.jsonl"
    path.write_text('{"prompt":"q","answer":"a"}')
    with pytest.raises(ValueError, match="two"):
        split_rows(grpo_problems(path, corpus, 5, 1))
    with pytest.raises(ValueError, match="line 1"):
        grpo_problems(path, corpus, 5, 2)
    for answer in [1, None, " ", "<|user|>"]:
        path.write_text(json.dumps({"prompt": "q", "answer": answer}))
        with pytest.raises(ValueError, match="line 1"):
            grpo_problems(path, corpus, 5, 1)


def test_rewards():
    assert tg.reward(" ４\n", "4") == 1 and tg.reward("4.", "4") == 0
    torch.testing.assert_close(
        tg.advantages(torch.tensor([[0, 1], [1, 1], [0, 0]])),
        torch.tensor([[-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
    )


@pytest.mark.parametrize(
    "adv,ratio,expected", [(1, 1.3, -1.2), (-1, 0.7, 0.8), (1, 1, -1), (-1, 1, 1)]
)
def test_clipping(adv, ratio, expected):
    current = torch.tensor([[float(ratio), 2.0]]).log().requires_grad_()
    old = torch.zeros_like(current, requires_grad=True)
    loss, stats = tg.grpo_loss(
        current,
        old,
        current.detach(),
        torch.tensor([adv]),
        torch.tensor([[True, False]]),
        0.2,
        1,
    )
    assert loss.item() == pytest.approx(expected)
    assert stats["kl"] == 0 and stats["clip_fraction"] == float(ratio != 1)
    loss.backward()
    assert old.grad is None and current.grad[0, 1] == 0


@pytest.mark.parametrize("mixed", [False, True])
def test_fixed_rollouts(corpus, monkeypatch, mixed):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    cfg = GRPOConfig(
        source="pretrain",
        max_steps=1,
        max_new_tokens=2,
        group_size=2,
        batch_size=1,
        kl_beta=0,
        warmup=0,
        lr=0.001,
    )
    cfg.dataset.write_text('{"prompt":"q","answer":"ab"}\n' * 2)
    seq = cycle([[EOS], corpus.encode("ab").ids if mixed else [EOS]])
    calls = []

    def fixed(model, prompt, sampling):
        assert sampling.top_k == 0 and sampling.top_p == sampling.temperature == 1
        calls.append(prompt)
        return [(t, []) for t in next(seq)]

    old_scores = []
    original = tg.grpo_loss

    def capture(current, old, *args):
        old_scores.append((old.clone(), current.detach().clone()))
        return original(current, old, *args)

    monkeypatch.setattr(tg, "generate_ids", fixed)
    monkeypatch.setattr(tg, "grpo_loss", capture)
    tg.grpo(cfg, device="cpu")
    assert len(calls) == 4 and len(old_scores) == 2
    assert torch.equal(old_scores[0][0], old_scores[1][0])
    assert torch.equal(*old_scores[0]) and torch.equal(*old_scores[1]) != mixed
    row = json.loads(checkpoint("grpo").with_name("metrics.jsonl").read_text())
    assert row["optimizer_steps"] == 2 * int(mixed)
    assert row["reward"] == row["reward_std"] == row["val_reward"] == 0.5 * int(mixed)
    assert row["zero_advantage_fraction"] == int(not mixed)
    result = read_state(checkpoint("grpo", "best"))
    assert result["best"] == row["val_reward"]
    base = read_state(checkpoint("pretrain"))
    assert (
        any(not torch.equal(t, result["model"][k]) for k, t in base["model"].items())
        == mixed
    )
    if not mixed:
        assert not result["optimizer"]["state"]
