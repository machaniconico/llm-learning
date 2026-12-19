"""Replays every stored training record and checks the hand written gradients.

Usage: python3 -I b-num-train-check.py <repo root>
Prints one JSON line. The training module is the one shipped under scripts/.
"""

import importlib.util
import json
import os
import sys

import numpy as np

H = 1e-6


def load_module(root):
    scripts = os.path.join(root, "scripts")
    sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(
        "real_training", os.path.join(scripts, "real_training.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records(root):
    base = os.path.join(root, "tests", "fixtures")

    def read(name):
        with open(os.path.join(base, name + ".json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    out = []
    m4 = read("m4-transformer-gpt")
    for rec in m4["ablations"]:
        out.append(("m4", rec, True))
    m5 = read("m5-training-bugzoo")
    out.append(("m5", m5["bugZoo"]["baseline"], True))
    for case in m5["bugZoo"]["cases"]:
        out.append(("m5", case["record"], False))
    m7 = read("m7-scaling-estimation")
    for i, pt in enumerate(m7["scaling"]["points"]):
        out.append(("m7", pt["record"], i == 0))
    return out


def replay(rt, rec):
    cfg = rec["config"]
    got = rt.train(cfg)
    problems = []
    losses = np.array(got["losses"], dtype=np.float64)
    want = np.array(rec["losses"], dtype=np.float64)
    if losses.shape != want.shape:
        problems.append("length %d vs %d" % (losses.size, want.size))
    elif not np.allclose(losses, want, rtol=1e-9, atol=1e-12):
        problems.append("curve differs by %.3g" % float(np.max(np.abs(losses - want))))
    if got.get("divergedAtStep") != rec["divergedAtStep"]:
        problems.append("divergedAtStep")
    if abs(float(got["heldOutLoss"]) - rec["heldOutLoss"]) > 1e-9 * max(1.0, abs(rec["heldOutLoss"])):
        problems.append("heldOutLoss")
    if "reportedMetric" in rec:
        if abs(float(got["reportedMetric"]) - rec["reportedMetric"]) > 1e-9 * max(1.0, abs(rec["reportedMetric"])):
            problems.append("reportedMetric")
    params = rt.init_params(cfg)
    size = int(sum(int(np.asarray(v).size) for v in params.values()))
    if size != rec["paramCount"]:
        problems.append("paramCount %d vs %d" % (size, rec["paramCount"]))
    return problems


def gradient_check(rt, rec):
    cfg = rec["config"]
    params = {k: np.array(v, dtype=np.float64) for k, v in rt.init_params(cfg).items()}
    rng = np.random.default_rng(7)
    t = min(6, int(cfg["contextLength"]))
    tokens = rng.integers(0, int(cfg["vocabSize"]), size=(2, t + 1)).astype(np.int64)
    loss, grads = rt.batch_loss_and_grads(cfg, params, tokens)
    worst, checked, problems = 0.0, 0, []
    if not np.isfinite(float(loss)):
        problems.append("non finite loss")
    for key in sorted(params):
        if key not in grads or np.asarray(grads[key]).shape != params[key].shape:
            problems.append("grad shape %s" % key)
            continue
        flat = params[key].reshape(-1)
        picks = rng.choice(flat.size, size=min(3, flat.size), replace=False)
        for idx in picks:
            up = {k: v.copy() for k, v in params.items()}
            dn = {k: v.copy() for k, v in params.items()}
            up[key].reshape(-1)[idx] += H
            dn[key].reshape(-1)[idx] -= H
            lu, _ = rt.batch_loss_and_grads(cfg, up, tokens)
            ld, _ = rt.batch_loss_and_grads(cfg, dn, tokens)
            num = (float(lu) - float(ld)) / (2 * H)
            ana = float(np.asarray(grads[key]).reshape(-1)[idx])
            err = abs(ana - num)
            ratio = err / (1e-6 * max(abs(ana), abs(num)) + 1e-9)
            worst = max(worst, ratio)
            checked += 1
    if worst > 1.0:
        problems.append("relative gradient error ratio %.3g" % worst)
    return {"checked": checked, "worstRatio": worst, "problems": problems}


def main():
    root = sys.argv[1]
    rt = load_module(root)
    replays, grads = [], []
    for name, rec, check_grad in records(root):
        replays.append({"fixture": name, "id": rec["id"], "problems": replay(rt, rec)})
        if check_grad:
            g = gradient_check(rt, rec)
            g.update({"fixture": name, "id": rec["id"]})
            grads.append(g)
    print(json.dumps({"replays": replays, "grads": grads}))


if __name__ == "__main__":
    main()
