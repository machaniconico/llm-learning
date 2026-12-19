import { describe, expect, it } from "vitest";
import {
  Value,
  runGraph,
  type GraphOp,
  type GraphSpec,
} from "../../src/numerics/autograd";
import {
  at,
  loadFixture,
  m1Schema,
  makeRng,
  maxAbsDiff,
  maxRelDiff,
  pick,
  randInt,
  randRange,
} from "../helpers/b-num-fixtures";

const fixture = loadFixture("m1-autograd", m1Schema);

// ---- independent forward evaluator (plain Math, no autograd) -------------

function forward(spec: GraphSpec, inputs: readonly number[]): number[] {
  const out: number[] = [];
  for (const node of spec.nodes) {
    switch (node.op) {
      case "input":
        out.push(at(inputs, node.index));
        break;
      case "const":
        out.push(node.value);
        break;
      case "add":
        out.push(at(out, node.a) + at(out, node.b));
        break;
      case "mul":
        out.push(at(out, node.a) * at(out, node.b));
        break;
      case "pow":
        out.push(Math.pow(at(out, node.a), node.exponent));
        break;
      case "tanh":
        out.push(Math.tanh(at(out, node.a)));
        break;
      case "relu":
        out.push(Math.max(0, at(out, node.a)));
        break;
      case "exp":
        out.push(Math.exp(at(out, node.a)));
        break;
    }
  }
  return out;
}

const OPS = ["add", "mul", "pow", "tanh", "relu", "exp"] as const;

interface RandomGraph {
  spec: GraphSpec;
  inputs: number[];
}

function randomGraph(seed: number): RandomGraph {
  const rng = makeRng(seed);
  const inputCount = randInt(rng, 2, 3);
  const inputs = Array.from({ length: inputCount }, () =>
    Math.round(randRange(rng, -1.5, 1.5) * 1000) / 1000,
  );
  const nodes: GraphOp[] = [];
  const values: number[] = [];
  inputs.forEach((v, index) => {
    nodes.push({ op: "input", index });
    values.push(v);
  });
  nodes.push({ op: "const", value: 0.75 });
  values.push(0.75);
  const wanted = nodes.length + randInt(rng, 7, 11);
  for (let guard = 0; nodes.length < wanted && guard < 2000; guard += 1) {
    const op = pick(rng, OPS);
    const a = randInt(rng, 0, nodes.length - 1);
    const b = randInt(rng, 0, nodes.length - 1);
    const va = at(values, a);
    const vb = at(values, b);
    let node: GraphOp;
    let value: number;
    if (op === "add") {
      node = { op, a, b };
      value = va + vb;
    } else if (op === "mul") {
      node = { op, a, b };
      value = va * vb;
    } else if (op === "pow") {
      const exponent = pick(rng, [2, 3, 0.5]);
      if (exponent === 0.5 && va < 0.05) continue;
      node = { op, a, exponent };
      value = Math.pow(va, exponent);
    } else if (op === "tanh") {
      node = { op, a };
      value = Math.tanh(va);
    } else if (op === "relu") {
      if (Math.abs(va) < 1e-3) continue;
      node = { op, a };
      value = Math.max(0, va);
    } else {
      if (Math.abs(va) > 3) continue;
      node = { op, a };
      value = Math.exp(va);
    }
    if (!Number.isFinite(value) || Math.abs(value) > 200) continue;
    nodes.push(node);
    values.push(value);
  }
  return { spec: { nodes, output: nodes.length - 1 }, inputs };
}

const SEEDS = Array.from({ length: 20 }, (_, i) => 1000 + 37 * i);
const graphs = SEEDS.map((seed) => randomGraph(seed));

function inputNodeIndexes(spec: GraphSpec): number[] {
  return spec.nodes.flatMap((n, i) => (n.op === "input" ? [i] : []));
}

function centralDifference(
  spec: GraphSpec,
  inputs: readonly number[],
  inputIndex: number,
): number {
  const h = 1e-5;
  const plus = [...inputs];
  const minus = [...inputs];
  plus[inputIndex] = at(inputs, inputIndex) + h;
  minus[inputIndex] = at(inputs, inputIndex) - h;
  const out = spec.output;
  return (at(forward(spec, plus), out) - at(forward(spec, minus), out)) / (2 * h);
}

function buildValues(spec: GraphSpec, inputs: readonly number[]): Value[] {
  const built: Value[] = [];
  for (const node of spec.nodes) {
    switch (node.op) {
      case "input":
        built.push(new Value(at(inputs, node.index)));
        break;
      case "const":
        built.push(new Value(node.value));
        break;
      case "add":
        built.push(at(built, node.a).add(at(built, node.b)));
        break;
      case "mul":
        built.push(at(built, node.a).mul(at(built, node.b)));
        break;
      case "pow":
        built.push(at(built, node.a).pow(node.exponent));
        break;
      case "tanh":
        built.push(at(built, node.a).tanh());
        break;
      case "relu":
        built.push(at(built, node.a).relu());
        break;
      case "exp":
        built.push(at(built, node.a).exp());
        break;
    }
  }
  return built;
}

describe("AC-M1-01 random graphs against central difference", () => {
  it("the 20 seeded graphs cover every operation and a reused node", () => {
    const used = new Set(graphs.flatMap((g) => g.spec.nodes.map((n) => n.op)));
    for (const op of ["add", "mul", "pow", "tanh", "relu", "exp"]) {
      expect(used.has(op as GraphOp["op"]), op).toBe(true);
    }
    const reused = graphs.some((g) => {
      const counts = new Map<number, number>();
      for (const n of g.spec.nodes) {
        for (const ref of [
          "a" in n ? n.a : -1,
          "b" in n ? n.b : -1,
        ]) {
          if (ref >= 0) counts.set(ref, (counts.get(ref) ?? 0) + 1);
        }
      }
      return [...counts.values()].some((c) => c >= 2);
    });
    expect(reused).toBe(true);
  });

  graphs.forEach((g, n) => {
    it(`runGraph graph ${n}: forward and input gradients`, () => {
      const result = runGraph(g.spec, g.inputs);
      expect(maxRelDiff(result.values, forward(g.spec, g.inputs))).toBeLessThan(
        1e-12,
      );
      for (const nodeIndex of inputNodeIndexes(g.spec)) {
        const node = at(g.spec.nodes, nodeIndex);
        if (node.op !== "input") continue;
        const numeric = centralDifference(g.spec, g.inputs, node.index);
        const analytic = at(result.grads, nodeIndex);
        const bound =
          1e-6 * Math.max(Math.abs(analytic), Math.abs(numeric)) + 1e-9;
        expect(Math.abs(analytic - numeric)).toBeLessThanOrEqual(bound);
      }
      expect(at(result.grads, g.spec.output)).toBe(1);
    });

    it(`Value graph ${n}: data and gradients match the same references`, () => {
      const built = buildValues(g.spec, g.inputs);
      at(built, g.spec.output).backward();
      expect(
        maxRelDiff(
          built.map((v) => v.data),
          forward(g.spec, g.inputs),
        ),
      ).toBeLessThan(1e-12);
      for (const nodeIndex of inputNodeIndexes(g.spec)) {
        const node = at(g.spec.nodes, nodeIndex);
        if (node.op !== "input") continue;
        const numeric = centralDifference(g.spec, g.inputs, node.index);
        const analytic = at(built, nodeIndex).grad;
        const bound =
          1e-6 * Math.max(Math.abs(analytic), Math.abs(numeric)) + 1e-9;
        expect(Math.abs(analytic - numeric)).toBeLessThanOrEqual(bound);
      }
    });

    it(`runGraph and Value agree on every node gradient (graph ${n})`, () => {
      const viaGraph = runGraph(g.spec, g.inputs);
      const built = buildValues(g.spec, g.inputs);
      at(built, g.spec.output).backward();
      expect(
        maxRelDiff(
          built.map((v) => v.grad),
          viaGraph.grads,
        ),
      ).toBeLessThan(1e-12);
    });
  });
});

describe("AC-M1-02 gradient accumulation on reused nodes", () => {
  for (const a of [-2.5, -0.3, 0.7, 3]) {
    it(`a*a + a at a=${a} gives 2a + 1`, () => {
      const x = new Value(a);
      const y = x.mul(x).add(x);
      y.backward();
      expect(y.data).toBeCloseTo(a * a + a, 12);
      expect(x.grad).toBeCloseTo(2 * a + 1, 12);
    });
  }

  it("a node used on three paths sums three contributions", () => {
    const x = new Value(1.5);
    const y = x.mul(x).mul(x).add(x).add(x.exp());
    y.backward();
    expect(x.grad).toBeCloseTo(3 * 1.5 * 1.5 + 1 + Math.exp(1.5), 12);
  });

  it("a shared intermediate propagates to both leaves", () => {
    const a = new Value(1.2);
    const b = new Value(-0.8);
    const c = a.mul(b);
    const e = c.mul(c).add(c);
    e.backward();
    expect(a.grad).toBeCloseTo((2 * 1.2 * -0.8 + 1) * -0.8, 12);
    expect(b.grad).toBeCloseTo((2 * 1.2 * -0.8 + 1) * 1.2, 12);
  });

  it("gradients start at zero and only the backward call fills them", () => {
    const a = new Value(2);
    const b = a.mul(a);
    expect(a.grad).toBe(0);
    expect(b.grad).toBe(0);
    b.backward();
    expect(b.grad).toBe(1);
    expect(a.grad).toBeCloseTo(4, 12);
  });
});

describe("AC-M1-03 single operation derivatives", () => {
  it("tanh uses 1 - tanh(x)^2", () => {
    for (const x of [-1.7, -0.2, 0.4, 2.1]) {
      const v = new Value(x);
      v.tanh().backward();
      expect(v.grad).toBeCloseTo(1 - Math.tanh(x) ** 2, 12);
    }
  });
  it("relu passes 1 for positive input and 0 for negative input", () => {
    const p = new Value(0.6);
    p.relu().backward();
    expect(p.grad).toBe(1);
    const n = new Value(-0.6);
    n.relu().backward();
    expect(n.grad).toBe(0);
  });
  it("exp is its own derivative", () => {
    const v = new Value(0.8);
    v.exp().backward();
    expect(v.grad).toBeCloseTo(Math.exp(0.8), 12);
  });
  it("pow uses n x^(n-1)", () => {
    for (const [x, n] of [
      [1.3, 3],
      [2.2, 2],
      [0.9, 0.5],
      [1.1, -1],
    ] as const) {
      const v = new Value(x);
      v.pow(n).backward();
      expect(v.grad).toBeCloseTo(n * Math.pow(x, n - 1), 12);
    }
  });
  it("the gradient of a sum splits to both operands, of a product swaps them", () => {
    const a = new Value(3);
    const b = new Value(-4);
    const s = a.add(b);
    s.backward();
    expect([a.grad, b.grad]).toEqual([1, 1]);
    const c = new Value(3);
    const d = new Value(-4);
    c.mul(d).backward();
    expect([c.grad, d.grad]).toEqual([-4, 3]);
  });
  it("the chain rule composes through a deep chain in topological order", () => {
    let node = new Value(0.3);
    const leaf = node;
    for (let i = 0; i < 12; i += 1) {
      node = node.mul(node).add(node).tanh();
    }
    node.backward();
    const f = (start: number): number => {
      let t = start;
      for (let i = 0; i < 12; i += 1) t = Math.tanh(t * t + t);
      return t;
    };
    const eps = 1e-6;
    const numeric = (f(0.3 + eps) - f(0.3 - eps)) / (2 * eps);
    expect(node.data).toBeCloseTo(f(0.3), 12);
    expect(Math.abs(leaf.grad - numeric)).toBeLessThan(
      1e-6 * Math.abs(numeric) + 1e-9,
    );
    const analytic = (start: number): number => {
      let t = start;
      let d = 1;
      for (let i = 0; i < 12; i += 1) {
        const th = Math.tanh(t * t + t);
        d *= (2 * t + 1) * (1 - th * th);
        t = th;
      }
      return d;
    };
    const expected = analytic(0.3);
    expect(Math.abs(leaf.grad - expected)).toBeLessThanOrEqual(
      1e-12 * Math.abs(expected),
    );
  });
  it("the chain rule keeps a large leaf gradient through a deep chain in topological order", () => {
    let node = new Value(0.1);
    const leaf = node;
    for (let i = 0; i < 12; i += 1) {
      node = node.mul(node).add(node).tanh();
    }
    node.backward();
    const f = (start: number): number => {
      let t = start;
      for (let i = 0; i < 12; i += 1) t = Math.tanh(t * t + t);
      return t;
    };
    const eps = 1e-6;
    const numeric = (f(0.1 + eps) - f(0.1 - eps)) / (2 * eps);
    expect(node.data).toBeCloseTo(f(0.1), 12);
    expect(Math.abs(leaf.grad - numeric)).toBeLessThan(
      1e-6 * Math.abs(numeric) + 1e-9,
    );
    const analytic = (start: number): number => {
      let t = start;
      let d = 1;
      for (let i = 0; i < 12; i += 1) {
        const th = Math.tanh(t * t + t);
        d *= (2 * t + 1) * (1 - th * th);
        t = th;
      }
      return d;
    };
    const expected = analytic(0.1);
    expect(Math.abs(leaf.grad - expected)).toBeLessThanOrEqual(
      1e-12 * Math.abs(expected),
    );
    expect(Math.abs(leaf.grad)).toBeGreaterThan(1e-3);
  });
});

describe("AC-M1-04 fixture agreement (visual graph and random graphs)", () => {
  it("random graphs reproduce the stored values and gradients within 1e-9", () => {
    for (const g of fixture.randomGraphs) {
      const spec: GraphSpec = { nodes: g.nodes, output: g.output };
      const result = runGraph(spec, g.inputs);
      expect(maxRelDiff(result.values, g.values), g.id).toBeLessThanOrEqual(
        1e-9,
      );
      expect(maxRelDiff(result.grads, g.grads), g.id).toBeLessThanOrEqual(1e-9);
    }
  });

  it("the stored random graphs satisfy the central difference themselves", () => {
    for (const g of fixture.randomGraphs) {
      const spec: GraphSpec = { nodes: g.nodes, output: g.output };
      for (const nodeIndex of inputNodeIndexes(spec)) {
        const node = at(g.nodes, nodeIndex);
        if (node.op !== "input") continue;
        const numeric = centralDifference(spec, g.inputs, node.index);
        const stored = at(g.grads, nodeIndex);
        expect(Math.abs(stored - numeric), g.id).toBeLessThanOrEqual(
          1e-6 * Math.max(Math.abs(stored), Math.abs(numeric)) + 1e-9,
        );
      }
    }
  });

  it("the fixture graphs cover all operations and a reused node", () => {
    const ops = new Set(
      fixture.randomGraphs.flatMap((g) => g.nodes.map((n) => n.op)),
    );
    for (const op of ["add", "mul", "pow", "tanh", "relu", "exp"]) {
      expect(ops.has(op as GraphOp["op"]), op).toBe(true);
    }
    expect(new Set(fixture.randomGraphs.map((g) => g.id)).size).toBe(
      fixture.randomGraphs.length,
    );
  });

  it("the visualisation graph equals runGraph node by node within 1e-9", () => {
    const spec: GraphSpec = {
      nodes: fixture.visual.nodes,
      output: fixture.visual.output,
    };
    expect(fixture.graph.length).toBe(spec.nodes.length);
    expect(new Set(fixture.graph.map((n) => n.id)).size).toBe(
      fixture.graph.length,
    );
    const result = runGraph(spec, fixture.visual.inputs);
    expect(
      maxAbsDiff(
        result.values,
        fixture.graph.map((n) => n.value),
      ),
    ).toBeLessThanOrEqual(1e-9);
    expect(
      maxAbsDiff(
        result.grads,
        fixture.graph.map((n) => n.grad),
      ),
    ).toBeLessThanOrEqual(1e-9);
    expect(
      maxAbsDiff(result.values, forward(spec, fixture.visual.inputs)),
    ).toBeLessThanOrEqual(1e-9);
  });
});

describe("AC-M1 robustness of runGraph", () => {
  const spec: GraphSpec = {
    nodes: [
      { op: "input", index: 0 },
      { op: "mul", a: 0, b: 0 },
      { op: "add", a: 1, b: 0 },
    ],
    output: 2,
  };

  it("does not mutate its inputs and is repeatable", () => {
    const frozen = Object.freeze({
      nodes: Object.freeze(spec.nodes.map((n) => Object.freeze({ ...n }))),
      output: 2,
    });
    const inputs = Object.freeze([3]);
    const first = runGraph(frozen as unknown as GraphSpec, inputs);
    const second = runGraph(frozen as unknown as GraphSpec, inputs);
    expect(first).toEqual(second);
    expect(first.values).toEqual([3, 9, 12]);
    expect(first.grads).toEqual([7, 1, 1]);
  });

  it("rejects forward references, bad indexes and missing inputs", () => {
    expect(() =>
      runGraph({ nodes: [{ op: "add", a: 0, b: 1 }], output: 0 }, []),
    ).toThrow(RangeError);
    expect(() =>
      runGraph(
        { nodes: [{ op: "input", index: 0 }, { op: "tanh", a: 5 }], output: 1 },
        [1],
      ),
    ).toThrow(RangeError);
    expect(() => runGraph(spec, [])).toThrow(RangeError);
    expect(() => runGraph({ nodes: spec.nodes, output: 9 }, [1])).toThrow(
      RangeError,
    );
  });
});
