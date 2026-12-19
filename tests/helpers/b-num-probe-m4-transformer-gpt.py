"""Independent behavioural probe for the M4 exercise (GPT forward, init, loss)."""

import math

import numpy as np


def to_params(raw):
    blocks = []
    for b in raw["blocks"]:
        blocks.append({k: np.array(v, dtype=np.float32) for k, v in b.items()})
    return {
        "wte": np.array(raw["wte"], dtype=np.float32),
        "wpe": np.array(raw["wpe"], dtype=np.float32),
        "blocks": blocks,
        "lnf_g": np.array(raw["lnf_g"], dtype=np.float32),
        "lnf_b": np.array(raw["lnf_b"], dtype=np.float32),
    }


def check(ns, fixtures):
    problems = []
    tiny = fixtures["tinyGpt"]
    params = to_params(tiny["params"])
    tokens = np.array(tiny["tokens"], dtype=np.int64)
    logits = np.asarray(ns["gpt_forward"](params, tiny["config"], tokens), dtype=np.float64)
    want = np.array(tiny["logits"], dtype=np.float64)
    if logits.shape != want.shape:
        problems.append("logits shape %s" % (logits.shape,))
    elif float(np.max(np.abs(logits - want))) > 1e-4:
        problems.append("logits differ from fixture")
    # causality: changing a later token must not change earlier logits
    if tokens.shape[1] >= 2:
        alt = tokens.copy()
        alt[:, -1] = (alt[:, -1] + 1) % tiny["config"]["vocabSize"]
        other = np.asarray(ns["gpt_forward"](params, tiny["config"], alt), dtype=np.float64)
        if float(np.max(np.abs(other[:, :-1] - logits[:, :-1]))) > 1e-5:
            problems.append("causality")
    # loss against an independent formula
    targets = np.array(tiny["tokens"], dtype=np.int64)
    flat = want.reshape(-1, want.shape[-1])
    z = flat - flat.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    expect = -float(np.mean(logp[np.arange(flat.shape[0]), targets.reshape(-1)]))
    got = float(ns["cross_entropy_loss"](want, targets))
    if abs(got - expect) > 1e-9:
        problems.append("cross entropy")
    # initial loss at ln V
    cfg = fixtures["initLoss"]["config"]
    v = cfg["vocabSize"]
    losses = []
    rng = np.random.default_rng(11)
    p0 = ns["init_params"](cfg, 3)
    for _ in range(20):
        toks = rng.integers(0, v, size=(2, min(8, cfg["contextLength"])))
        lg = np.asarray(ns["gpt_forward"](p0, cfg, toks), dtype=np.float64)
        losses.append(float(ns["cross_entropy_loss"](lg[:, :-1], toks[:, 1:])))
    if abs(float(np.mean(losses)) - math.log(v)) > 0.1:
        problems.append("initial loss not ln V")
    if not np.array_equal(
        np.asarray(ns["init_params"](cfg, 3)["wte"]), np.asarray(p0["wte"])
    ):
        problems.append("init not deterministic")
    return problems
