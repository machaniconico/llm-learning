export type GraphOp =
  | { op: "input"; index: number }
  | { op: "const"; value: number }
  | { op: "add" | "mul"; a: number; b: number }
  | { op: "pow"; a: number; exponent: number }
  | { op: "tanh" | "relu" | "exp"; a: number };
export interface GraphSpec {
  nodes: GraphOp[];
  output: number;
}

// Keep an edge per operand (including duplicate operands), with its local derivative.
export class Value {
  grad = 0;
  constructor(
    public data: number,
    private edges: [Value, number][] = [],
  ) {}
  add(o: Value): Value {
    return new Value(this.data + o.data, [
      [this, 1],
      [o, 1],
    ]);
  }
  mul(o: Value): Value {
    return new Value(this.data * o.data, [
      [this, o.data],
      [o, this.data],
    ]);
  }
  pow(n: number): Value {
    return new Value(this.data ** n, [
      [this, n === 0 ? 0 : n * this.data ** (n - 1)],
    ]);
  }
  tanh(): Value {
    const y = Math.tanh(this.data);
    return new Value(y, [[this, 1 - y * y]]);
  }
  relu(): Value {
    return new Value(Math.max(0, this.data), [[this, Number(this.data > 0)]]);
  }
  exp(): Value {
    const y = Math.exp(this.data);
    return new Value(y, [[this, y]]);
  }
  backward(
    record?: (
      from: Value,
      to: Value,
      operand: number,
      local: number,
      contribution: number,
      before: number,
    ) => void,
  ) {
    const queue: Value[] = [];
    const seen = new Set<Value>();
    const stack: [Value, boolean][] = [[this, false]];
    while (stack.length) {
      const [v, finish] = stack.pop()!;
      if (finish) queue.push(v);
      else if (!seen.has(v)) {
        seen.add(v);
        v.grad = 0;
        stack.push([v, true]);
        for (const [parent] of v.edges) stack.push([parent, false]);
      }
    }
    this.grad = 1;
    for (const v of queue.reverse())
      for (const [operand, [parent, local]] of v.edges.entries()) {
        const before = parent.grad;
        const contribution = v.grad * local;
        parent.grad += contribution;
        record?.(v, parent, operand, local, contribution, before);
      }
  }
}

export interface GradientEdge {
  from: number;
  to: number;
  operand: number;
  local: number;
  contribution: number;
  before: number;
  after: number;
}

function evaluate(
  spec: GraphSpec,
  inputs: readonly number[],
  edges?: GradientEdge[],
) {
  const nodes: Value[] = [];
  function at<T>(list: readonly T[], index: number): T {
    if (!Number.isInteger(index) || index < 0 || index >= list.length)
      throw new RangeError("計算グラフの参照先を確認してください");
    return list[index]!;
  }
  function forward(node: GraphOp): Value {
    switch (node.op) {
      case "input":
        return new Value(at(inputs, node.index));
      case "const":
        return new Value(node.value);
      case "pow":
        return at(nodes, node.a).pow(node.exponent);
      case "add":
      case "mul":
        return at(nodes, node.a)[node.op](at(nodes, node.b));
      case "tanh":
      case "relu":
      case "exp":
        return at(nodes, node.a)[node.op]();
      default:
        throw new RangeError("未定義の演算です");
    }
  }
  for (const node of spec.nodes) nodes.push(forward(node));
  const output = at(nodes, spec.output);
  if (edges) {
    const ids = new Map(nodes.map((node, i) => [node, i]));
    output.backward((from, to, operand, local, contribution, before) => {
      edges.push({
        from: ids.get(from)!,
        to: ids.get(to)!,
        operand,
        local,
        contribution,
        before,
        after: to.grad,
      });
    });
  } else output.backward();
  return { values: nodes.map((n) => n.data), grads: nodes.map((n) => n.grad) };
}
export function runGraph(spec: GraphSpec, inputs: readonly number[]) {
  return evaluate(spec, inputs);
}

// Each entry records one addition in backward order, even for repeated operands.
export function traceGraph(spec: GraphSpec, inputs: readonly number[]) {
  const edges: GradientEdge[] = [];
  return { ...evaluate(spec, inputs, edges), edges };
}

export const reuseGraph: GraphSpec = {
  nodes: [
    { op: "input", index: 0 },
    { op: "mul", a: 0, b: 0 },
    { op: "add", a: 1, b: 0 },
  ],
  output: 2,
};

export function surface(x: number, y: number) {
  const a = new Value(x),
    b = new Value(y);
  const z = a
    .mul(b)
    .tanh()
    .add(a.mul(a).mul(new Value(0.25)));
  z.backward();
  return { z: z.data, gradX: a.grad, gradY: b.grad };
}
export function reuse(a: number) {
  const x = new Value(a);
  const y = x.mul(x).add(x);
  y.backward();
  return { value: y.data, grad: x.grad };
}
