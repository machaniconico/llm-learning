"""Independent behavioural probe for the M8 exercise (evaluation statistics)."""

import math

import numpy as np


def check(ns, fixtures):
    problems = []
    se = fixtures["se"]
    if abs(float(ns["standard_error"](se["p"], se["n"])) - se["value"]) > 1e-12:
        problems.append("standard error")
    if round(float(ns["standard_error"](0.8, 500)), 4) != 0.0179:
        problems.append("se rounding")
    d = fixtures["paired"]
    a = np.array(d["a"], dtype=np.int64)
    b = np.array(d["b"], dtype=np.int64)
    z, pz = ns["unpaired_z_test"](a, b)
    if abs(float(z) - d["unpaired"]["z"]) > 1e-10:
        problems.append("unpaired z")
    if abs(float(pz) - d["unpaired"]["pValue"]) > 1e-7:
        problems.append("unpaired p")
    stat, pp = ns["mcnemar_test"](a, b)
    if abs(float(stat) - d["paired"]["statistic"]) > 1e-10:
        problems.append("mcnemar statistic")
    if abs(float(pp) - d["paired"]["pValue"]) > 1e-7:
        problems.append("mcnemar p")
    if not (float(pz) >= 0.05 and float(pp) < 0.05):
        problems.append("significance pattern")
    for row in fixtures["power"]:
        got = int(ns["required_sample_size"](row["p"], row["delta"], row["alpha"], row["power"]))
        if got != row["perGroup"]:
            problems.append("power %r" % (row["p"],))
    data = [1] * 80 + [0] * 20
    lo, hi, mean = ns["bootstrap_ci"](data, 400, 7)
    lo2, hi2, mean2 = ns["bootstrap_ci"](data, 400, 7)
    if (lo, hi, mean) != (lo2, hi2, mean2):
        problems.append("bootstrap not deterministic")
    if not (0.6 < float(lo) < 0.8 < float(hi) < 0.95) or abs(float(mean) - 0.8) > 1e-12:
        problems.append("bootstrap interval")
    wide = ns["bootstrap_ci"](data, 400, 7, 0.99)
    if not (float(wide[1]) - float(wide[0]) >= float(hi) - float(lo)):
        problems.append("bootstrap confidence monotone")
    big = ns["bootstrap_ci"]([1] * 800 + [0] * 200, 400, 7)
    if not (float(big[1]) - float(big[0]) < float(hi) - float(lo)):
        problems.append("bootstrap narrows with n")
    return problems
