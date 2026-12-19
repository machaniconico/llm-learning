"""Independent behavioural probe for the M5 exercise (AdamW, schedule, clip, overfit)."""

import numpy as np


def check(ns, fixtures):
    problems = []
    for case in fixtures["adamw"]:
        h = case["hyper"]
        p = np.array(case["params0"], dtype=np.float64)
        m = np.zeros_like(p)
        v = np.zeros_like(p)
        worst = 0.0
        for t, (g, want) in enumerate(zip(case["grads"], case["trajectory"]), start=1):
            p, m, v = ns["adamw_step"](
                p, np.array(g, dtype=np.float64), m, v, t,
                h["lr"], h["beta1"], h["beta2"], h["eps"], h["weightDecay"],
            )
            p = np.asarray(p, dtype=np.float64)
            m = np.asarray(m, dtype=np.float64)
            v = np.asarray(v, dtype=np.float64)
            worst = max(worst, float(np.max(np.abs(p - np.array(want)))))
        if worst > 1e-10:
            problems.append("adamw %s %.3g" % (case["id"], worst))
    for case in fixtures["schedule"]:
        for pt in case["points"]:
            lr = float(ns["lr_at_step"](pt["step"], case["peakLr"], case["warmupSteps"], case["totalSteps"], case["minLr"]))
            if abs(lr - pt["lr"]) > 1e-10:
                problems.append("schedule %s step %d" % (case["id"], pt["step"]))
    default = float(ns["lr_at_step"](0, 1.0, 10, 100))
    if abs(default) > 1e-12:
        problems.append("lr at step 0")
    for case in fixtures["clip"]:
        grads = [np.array(g, dtype=np.float64) for g in case["grads"]]
        clipped, norm = ns["clip_global_norm"](grads, case["maxNorm"])
        if abs(float(norm) - case["norm"]) > 1e-10:
            problems.append("clip norm %s" % case["id"])
        for got, want in zip(clipped, case["clipped"]):
            if float(np.max(np.abs(np.asarray(got) - np.array(want)))) > 1e-10:
                problems.append("clip values %s" % case["id"])
                break
    result = ns["overfit_single_batch"](0, 500)
    losses = [float(x) for x in result["losses"]]
    if not losses or len(losses) > 500 or min(losses) >= 0.05:
        problems.append("overfit")
    if losses and not all(np.isfinite(losses)):
        problems.append("overfit non finite")
    return problems
