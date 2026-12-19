"""Independent behavioural probe for the M6 exercise (KV cache decoding)."""

import numpy as np


def to_params(raw):
    blocks = [{k: np.array(v, dtype=np.float64) for k, v in b.items()} for b in raw["blocks"]]
    return {
        "wte": np.array(raw["wte"], dtype=np.float64),
        "wpe": np.array(raw["wpe"], dtype=np.float64),
        "blocks": blocks,
        "lnf_g": np.array(raw["lnf_g"], dtype=np.float64),
        "lnf_b": np.array(raw["lnf_b"], dtype=np.float64),
    }


def check(ns, fixtures):
    problems = []
    trace = fixtures["kvTrace"]
    params = to_params(trace["params"])
    tokens = list(trace["tokens"][0])
    want = np.array(trace["logits"], dtype=np.float64)
    if want.ndim == 3:
        want = want[0]
    total = len(tokens)
    for use_cache in (False, True):
        logits, counted = ns["incremental_logits"](params, trace["config"], tokens, use_cache)
        logits = np.asarray(logits, dtype=np.float64)
        if logits.shape != want.shape:
            problems.append("shape cache=%s %s" % (use_cache, logits.shape))
            continue
        if float(np.max(np.abs(logits - want))) > 1e-5:
            problems.append("logits cache=%s" % use_cache)
        expected_count = total if use_cache else total * (total + 1) // 2
        if int(counted) != expected_count:
            problems.append("count cache=%s got %s" % (use_cache, counted))
    for row in fixtures["counters"]:
        t = row["seqLen"]
        if row["withoutCache"] != t * (t + 1) // 2 or row["withCache"] != t:
            problems.append("fixture counter")
    prefix = tokens[: max(2, total // 2)]
    a, _ = ns["incremental_logits"](params, trace["config"], prefix, True)
    b, _ = ns["incremental_logits"](params, trace["config"], prefix, False)
    if float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) > 1e-5:
        problems.append("prefix equality")
    return problems
