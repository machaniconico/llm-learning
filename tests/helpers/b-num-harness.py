"""Independent grading and mutation harness for the Milestone 1B numerical tests.

Usage: python3 -I b-num-harness.py <payload.json>
The payload names every input. The report is written as JSON to payload["outPath"].
Learner code is executed in a fresh namespace per run. Hidden tests follow the
frozen 1A convention: exec in the solution namespace, every top level test_*
function is called in definition order, an exception is a failure.
"""

import ast
import contextlib
import copy
import importlib.util
import io
import json
import random
import signal
import sys
import time
import traceback


class Timeout(BaseException):
    pass


def _on_alarm(signum, frame):
    raise Timeout()


def with_timeout(seconds, fn):
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def quiet():
    sink_out, sink_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(sink_out), contextlib.redirect_stderr(sink_err):
        yield


def describe(exc):
    if isinstance(exc, Timeout):
        return "timeout"
    text = "%s: %s" % (type(exc).__name__, exc)
    return text.replace("\n", " ")[:300]


def load(code, seconds):
    ns = {"__name__": "learner"}
    with quiet():
        with_timeout(seconds, lambda: exec(compile(code, "<learner>", "exec"), ns))
    return ns


def test_names(source):
    tree = ast.parse(source)
    return [
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    ]


def run_hidden(code, tests, per_test_s):
    started = time.perf_counter()
    names = test_names(tests)
    try:
        ns = load(code, per_test_s)
        with quiet():
            with_timeout(per_test_s, lambda: exec(compile(tests, "<hidden>", "exec"), ns))
    except BaseException as exc:  # noqa: BLE001
        return {
            "loaded": False,
            "error": describe(exc),
            "testNames": names,
            "results": [{"name": n, "passed": False, "message": describe(exc)} for n in names],
            "durationMs": (time.perf_counter() - started) * 1000.0,
        }
    results = []
    for name in names:
        fn = ns.get(name)
        try:
            with quiet():
                with_timeout(per_test_s, fn)
            results.append({"name": name, "passed": True, "message": ""})
        except BaseException as exc:  # noqa: BLE001
            results.append({"name": name, "passed": False, "message": describe(exc)})
    return {
        "loaded": True,
        "error": "",
        "testNames": names,
        "results": results,
        "durationMs": (time.perf_counter() - started) * 1000.0,
    }


def run_probe(probe, code, fixtures, seconds):
    try:
        ns = load(code, seconds)
    except BaseException as exc:  # noqa: BLE001
        return ["load: " + describe(exc)]
    try:
        with quiet():
            out = with_timeout(seconds, lambda: probe.check(ns, fixtures))
        return [str(x) for x in out]
    except BaseException as exc:  # noqa: BLE001
        return ["crash: " + describe(exc) + " | " + traceback.format_exc().splitlines()[-3:][0].strip()]


def importable(code, seconds):
    try:
        load(code, seconds)
        return True
    except BaseException:  # noqa: BLE001
        return False


# ---- AST mutation --------------------------------------------------------------

BIN_SWAP = {
    ast.Add: [ast.Sub],
    ast.Sub: [ast.Add],
    ast.Mult: [ast.Add, ast.Div],
    ast.Div: [ast.Mult],
    ast.Pow: [ast.Mult],
    ast.Mod: [ast.Mult],
    ast.MatMult: [ast.Mult],
}
CMP_SWAP = {
    ast.Lt: [ast.LtE, ast.Gt],
    ast.LtE: [ast.Lt],
    ast.Gt: [ast.GtE, ast.Lt],
    ast.GtE: [ast.Gt],
    ast.Eq: [ast.NotEq],
    ast.NotEq: [ast.Eq],
}
ATTR_SWAP = {
    "mean": "sum",
    "sum": "mean",
    "max": "min",
    "min": "max",
    "sqrt": "square",
    "tanh": "sinh",
    "cos": "sin",
    "sin": "cos",
    "exp": "log1p",
    "transpose": "copy",
    "argmax": "argmin",
}


def sites(tree):
    """Yield (index, description) for every candidate mutation in a stable order."""
    found = []
    for i, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_SWAP:
            for k in BIN_SWAP[type(node.op)]:
                found.append((i, "binop:%s>%s" % (type(node.op).__name__, k.__name__), k))
        elif isinstance(node, ast.AugAssign):
            found.append((i, "augassign>assign", None))
            found.append((i, "stmt-delete", None))
            for k in BIN_SWAP.get(type(node.op), []):
                found.append((i, "augop:%s>%s" % (type(node.op).__name__, k.__name__), k))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP_SWAP:
            for k in CMP_SWAP[type(node.ops[0])]:
                found.append((i, "compare:%s>%s" % (type(node.ops[0]).__name__, k.__name__), k))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            v = node.value
            alts = [v + 1, 0 if v != 0 else 1]
            if isinstance(v, float):
                alts += [v * 2.0, v * 0.5]
            for a in alts:
                found.append((i, "const:%r>%r" % (v, a), a))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
            found.append((i, "unary-drop", None))
        elif isinstance(node, ast.BoolOp):
            found.append((i, "boolop-swap", None))
        elif isinstance(node, ast.If):
            found.append((i, "if-negate", None))
        elif isinstance(node, ast.Attribute) and node.attr in ATTR_SWAP:
            found.append((i, "attr:%s>%s" % (node.attr, ATTR_SWAP[node.attr]), ATTR_SWAP[node.attr]))
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                found.append((i, "stmt-delete", None))
    return found


def mutate(source, index, desc, arg):
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    node = nodes[index]
    parents = {}
    for p in nodes:
        for field, value in ast.iter_fields(p):
            if isinstance(value, list):
                for pos, item in enumerate(value):
                    if item is node:
                        parents = {"parent": p, "field": field, "pos": pos}
            elif value is node:
                parents = {"parent": p, "field": field, "pos": None}
    kind = desc.split(":")[0]
    if kind == "binop":
        node.op = arg()
    elif kind == "augop":
        node.op = arg()
    elif kind == "augassign>assign":
        new = ast.Assign(targets=[node.target], value=node.value)
        new.targets[0].ctx = ast.Store()
        _set(parents, new)
    elif kind == "compare":
        node.ops = [arg()]
    elif kind == "const":
        node.value = arg
    elif kind == "unary-drop":
        _set(parents, node.operand)
    elif kind == "boolop-swap":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif kind == "if-negate":
        node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
    elif kind == "attr":
        node.attr = arg
    elif kind == "stmt-delete":
        _set(parents, ast.Pass())
    else:
        raise ValueError(desc)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _set(parents, new):
    if not parents:
        raise ValueError("no parent")
    p, field, pos = parents["parent"], parents["field"], parents["pos"]
    if pos is None:
        setattr(p, field, new)
    else:
        getattr(p, field)[pos] = new


def generate_mutants(reference, seed):
    base = ast.unparse(ast.parse(reference))
    tree = ast.parse(reference)
    seen = {base}
    out = []
    for index, desc, arg in sites(tree):
        kind = desc.split(":")[0]
        callable_arg = (lambda a=arg: a()) if kind in ("binop", "augop", "compare") else arg
        try:
            code = mutate(reference, index, desc, callable_arg)
            compile(code, "<mutant>", "exec")
        except Exception:  # noqa: BLE001
            continue
        if code in seen:
            continue
        seen.add(code)
        out.append({"id": "gen-%04d" % len(out), "desc": "%d:%s" % (index, desc), "code": code})
    random.Random(seed).shuffle(out)
    return out


# ---- main -----------------------------------------------------------------------


def main():
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    with open(payload["fixturesPath"], "r", encoding="utf-8") as fh:
        fixtures = json.load(fh)
    spec = importlib.util.spec_from_file_location("b_num_probe", payload["probePath"])
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    per = float(payload.get("timeoutS", 8))
    tests = payload["hiddenTests"]
    report = {"slug": payload["slug"]}

    report["referenceProbe"] = run_probe(probe, payload["reference"], fixtures, per * 2)
    report["referenceRuns"] = [run_hidden(payload["reference"], tests, per) for _ in range(int(payload.get("repeat", 3)))]
    report["starter"] = {
        "probe": run_probe(probe, payload["starter"], fixtures, per),
        "hidden": run_hidden(payload["starter"], tests, per),
    }
    shipped = []
    for m in payload["shipped"]:
        shipped.append(
            {
                "id": m["id"],
                "importable": importable(m["code"], per),
                "probe": run_probe(probe, m["code"], fixtures, per),
                "hidden": run_hidden(m["code"], tests, per),
            }
        )
    report["shipped"] = shipped

    candidates = generate_mutants(payload["reference"], int(payload.get("seed", 1)))
    cap = int(payload.get("maxMutants", 60))
    deadline = time.perf_counter() + float(payload.get("budgetS", 420))
    evaluated, discarded, rows = 0, 0, []
    for cand in candidates:
        if evaluated >= cap or time.perf_counter() > deadline:
            break
        if not importable(cand["code"], per):
            discarded += 1
            continue
        evaluated += 1
        fails = run_probe(probe, cand["code"], fixtures, per)
        row = {"id": cand["id"], "desc": cand["desc"], "probeFailed": len(fails) > 0, "probe": fails[:2], "hiddenFailed": None}
        if fails:
            res = run_hidden(cand["code"], tests, per)
            row["hiddenFailed"] = [r["name"] for r in res["results"] if not r["passed"]]
            row["code"] = cand["code"] if not row["hiddenFailed"] else ""
        rows.append(row)
    report["generated"] = {"candidates": len(candidates), "evaluated": evaluated, "discarded": discarded, "mutants": rows}
    with open(payload["outPath"], "w", encoding="utf-8") as fh:
        json.dump(report, fh)


if __name__ == "__main__":
    main()
