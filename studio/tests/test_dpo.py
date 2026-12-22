import json
import math

import pytest
import torch
from tokenizers import normalizers

from small_llm.config import DATA, DPOConfig, TrainConfig
from small_llm.data import dpo_pairs, prepare, split_rows
from small_llm.tokenizer import EOS
from small_llm.train_dpo import dpo, dpo_loss, token_logps
from small_llm.train_pretrain import (
    checkpoint,
    load_model,
    preference_models,
    pretrain,
    read_state,
)


@pytest.mark.parametrize("beta", [0, -1, float("inf"), float("nan")])
def test_invalid_beta(beta):
    with pytest.raises(ValueError):
        DPOConfig(beta=beta)


def test_pairs(corpus):
    path = DATA / "pairs.jsonl"
    valid = {"prompt": "q", "chosen": "a", "rejected": "b"}
    corpus.normalizer = normalizers.Lowercase()
    for bad in [
        {},
        valid | {"prompt": " "},
        valid | {"chosen": 1},
        valid | {"rejected": "<|pad|>"},
        valid | {"chosen": "B"},
    ]:
        path.write_text(json.dumps(valid) + "\n" + json.dumps(bad))
        with pytest.raises(ValueError, match="line 2"):
            dpo_pairs(path, corpus, 10)
    path.write_text(json.dumps(valid))
    with pytest.raises(ValueError, match="line 1"):
        dpo_pairs(path, corpus, 4)
    with pytest.raises(ValueError, match="two"):
        split_rows(dpo_pairs(path, corpus, 5))
    x, y = dpo_pairs(path, corpus, 9)[0][0]
    assert y.tolist() == [-100] * 3 + corpus.encode("a").ids + [EOS] + [-100] * 4
    logits = torch.randn(1, 9, 262)
    lp = token_logps(lambda _: logits, x[None], y[None])
    expected = logits.log_softmax(-1)[0]
    torch.testing.assert_close(lp.sum(), expected[3, y[3]] + expected[4, EOS])
    assert lp.count_nonzero() == 2


def test_dpo_direction_and_frozen_reference(corpus):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    path = prepare("dpo-demo")
    assert len(dpo_pairs(path, corpus, 32)) == 4
    path.write_text(
        (json.dumps({"prompt": "q", "chosen": "a", "rejected": "bc"}) + "\n") * 2
    )
    cfg = DPOConfig(
        source="pretrain",
        source_which="best",
        batch_size=1,
        max_steps=1,
        lr=0.001,
        warmup=0,
    )
    _, policy, ref = preference_models(cfg, "cpu")
    before = {k: v.clone() for k, v in ref.state_dict().items()}
    assert policy is not ref and not any(p.requires_grad for p in ref.parameters())
    x, y = [torch.stack(z) for z in zip(*dpo_pairs(path, corpus, 32)[0])]

    def scores(m):
        return token_logps(m, x, y).sum(-1)[None]

    baseline = scores(ref)
    loss, row = dpo_loss(scores(policy), baseline, cfg.beta)
    assert loss.item() == pytest.approx(math.log(2))
    assert row["margin"] == row["accuracy"] == 0
    loss.backward()
    assert all(p.grad is None for p in ref.parameters())
    dpo(cfg, device="cpu")
    trained = scores(load_model(checkpoint("dpo", "best"), corpus, "cpu"))
    margin = dpo_loss(trained, baseline, cfg.beta)[1]["margin"]
    assert margin > 0
    assert dpo_loss(trained.flip(-1), baseline.flip(-1), cfg.beta)[1][
        "margin"
    ] == pytest.approx(-margin)
    assert all(
        torch.equal(v, read_state(checkpoint("pretrain", "best"))["model"][k])
        for k, v in before.items()
    )
