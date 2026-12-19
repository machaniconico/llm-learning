"""Independent behavioural probe for the M1 exercise (Value class)."""

import math


def build(ns, nodes, inputs):
    value_cls = ns["Value"]
    out = []
    leaves = []
    for node in nodes:
        op = node["op"]
        if op == "input":
            v = value_cls(float(inputs[node["index"]]))
            leaves.append(v)
        elif op == "const":
            v = value_cls(float(node["value"]))
        elif op == "add":
            v = out[node["a"]] + out[node["b"]]
        elif op == "mul":
            v = out[node["a"]] * out[node["b"]]
        elif op == "pow":
            v = out[node["a"]] ** node["exponent"]
        elif op == "tanh":
            v = out[node["a"]].tanh()
        elif op == "relu":
            v = out[node["a"]].relu()
        elif op == "exp":
            v = out[node["a"]].exp()
        else:
            raise ValueError(op)
        out.append(v)
    return out


def forward(nodes, inputs):
    vals = []
    for node in nodes:
        op = node["op"]
        if op == "input":
            vals.append(float(inputs[node["index"]]))
        elif op == "const":
            vals.append(float(node["value"]))
        elif op == "add":
            vals.append(vals[node["a"]] + vals[node["b"]])
        elif op == "mul":
            vals.append(vals[node["a"]] * vals[node["b"]])
        elif op == "pow":
            vals.append(vals[node["a"]] ** node["exponent"])
        elif op == "tanh":
            vals.append(math.tanh(vals[node["a"]]))
        elif op == "relu":
            vals.append(max(0.0, vals[node["a"]]))
        else:
            vals.append(math.exp(vals[node["a"]]))
    return vals


def check(ns, fixtures):
    problems = []
    for case in fixtures["randomGraphs"][:20]:
        nodes, inputs = case["nodes"], case["inputs"]
        try:
            built = build(ns, nodes, inputs)
            built[case["output"]].backward()
        except Exception as exc:  # noqa: BLE001
            problems.append("%s: %s" % (case["id"], exc))
            continue
        for i, v in enumerate(built):
            if abs(v.data - case["values"][i]) > 1e-9 * max(1.0, abs(case["values"][i])):
                problems.append("%s value %d" % (case["id"], i))
                break
        leaf_nodes = [i for i, n in enumerate(nodes) if n["op"] == "input"]
        for i in leaf_nodes:
            plus = list(inputs)
            minus = list(inputs)
            k = nodes[i]["index"]
            plus[k] += 1e-5
            minus[k] -= 1e-5
            num = (forward(nodes, plus)[case["output"]] - forward(nodes, minus)[case["output"]]) / 2e-5
            got = built[i].grad
            if abs(got - num) > 1e-6 * max(abs(got), abs(num)) + 1e-9:
                problems.append("%s grad %d" % (case["id"], i))
                break
    v = ns["Value"]
    a = v(3.0)
    b = a * a + a
    b.backward()
    if abs(a.grad - 7.0) > 1e-12:
        problems.append("reuse accumulation")
    x = v(0.5)
    y = (x * x).tanh() + x.exp() + (x * v(-1.0)).relu()
    y.backward()
    expect = (1 - math.tanh(0.25) ** 2) * 1.0 + math.exp(0.5) + 0.0
    if abs(x.grad - expect) > 1e-9:
        problems.append("mixed gradient")
    z = v(2.0)
    w = z * z * z
    w.backward()
    if abs(z.grad - 12.0) > 1e-9:
        problems.append("triple reuse")
    return problems
