"""Independent behavioural probe for the M7 exercise (budget and power law)."""

import math

import numpy as np


def check(ns, fixtures):
    problems = []
    for case in fixtures["calculator"]:
        c = case["config"]
        flops = float(ns["training_flops"](c["params"], c["tokens"]))
        if abs(flops - case["flops"]) > 1e-12 * abs(case["flops"]):
            problems.append("flops %s" % case["id"])
        hours = float(ns["gpu_hours"](case["flops"], c["peakFlopsPerGpu"], c["utilization"]))
        if abs(hours - case["gpuHours"]) > 1e-12 * abs(case["gpuHours"]):
            problems.append("gpu hours %s" % case["id"])
    base = float(ns["training_flops"](7e9, 140e9))
    if abs(base - 5.88e21) > 1e-9 * 5.88e21:
        problems.append("baseline flops")
    hours = float(ns["gpu_hours"](5.88e21, 312e12, 0.4))
    if abs(hours - (6*7e9*140e9/(312e12*0.4)/3600)) > 1e-6 * 13087.5:
        problems.append("baseline hours")
    scaling = fixtures["scaling"]
    xs = [p[scaling["fit"]["xColumn"]] for p in scaling["points"]]
    ys = [p[scaling["fit"]["yColumn"]] for p in scaling["points"]]
    exponent, intercept = ns["fit_power_law"](xs, ys)
    if abs(float(exponent) - scaling["fit"]["exponent"]) > 1e-10:
        problems.append("exponent")
    if abs(float(intercept) - scaling["fit"]["intercept"]) > 1e-8:
        problems.append("intercept")
    xs2 = [1.0, 2.0, 4.0, 8.0, 16.0]
    ys2 = [3.0 * x ** -0.5 for x in xs2]
    e2, i2 = ns["fit_power_law"](xs2, ys2)
    if abs(float(e2) + 0.5) > 1e-10 or abs(float(i2) - math.log(3.0)) > 1e-10:
        problems.append("exact power law")
    return problems
