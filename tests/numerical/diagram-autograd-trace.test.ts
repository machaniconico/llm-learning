import { expect, it } from "vitest";
import {
  reuse,
  runGraph,
  traceGraph,
  reuseGraph,
  type GraphSpec,
} from "../../src/numerics/autograd";

it.each([-2.5, 0, 0.1, 2, 3, 10])(
  "preserves repeated operands at a=%s",
  (a) => {
    const { edges, ...result } = traceGraph(reuseGraph, [a]);
    expect(result).toEqual(runGraph(reuseGraph, [a]));
    expect({ value: result.values[2], grad: result.grads[0] }).toEqual(
      reuse(a),
    );
    expect(edges.map((e) => [e.from, e.to, e.operand])).toEqual([
      [2, 1, 0],
      [2, 0, 1],
      [1, 0, 0],
      [1, 0, 1],
    ]);
    expect(
      edges
        .filter((e) => e.to === 0)
        .reduce((sum, e) => sum + e.contribution, 0),
    ).toBe(result.grads[0]);
  },
);
it("records each addition into a at a=3", () => {
  const { values, grads, edges } = traceGraph(reuseGraph, [3]);
  expect(values).toEqual([3, 9, 12]);
  expect(grads).toEqual([7, 1, 1]);
  const input = edges.filter((e) => e.to === 0);
  expect(input.map((e) => [e.before, e.contribution, e.after])).toEqual([
    [0, 1, 1],
    [1, 3, 4],
    [4, 3, 7],
  ]);
  expect(input.reduce((sum, e) => sum + e.contribution, 0)).toBe(7);
});
it("uses accumulated upstream gradients and omits disconnected edges", () => {
  const graph: GraphSpec = {
    nodes: [
      { op: "input", index: 0 },
      { op: "pow", a: 0, exponent: 2 },
      { op: "add", a: 1, b: 1 },
      { op: "exp", a: 0 },
    ],
    output: 2,
  };
  const { edges, ...result } = traceGraph(graph, [2]);
  expect(result).toEqual(runGraph(graph, [2]));
  expect(edges).toHaveLength(3);
  expect(edges.at(-1)).toMatchObject({ local: 4, contribution: 8, after: 8 });
});
