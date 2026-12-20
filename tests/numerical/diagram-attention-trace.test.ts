import { expect, it } from "vitest";
import {
  attentionTrace,
  scaledDotProductAttention,
} from "../../src/numerics/attention";
import { matrixFromRows, matrixToRows } from "../../src/numerics/matrix";
const q = matrixFromRows([
    [1, 1, 1, 1],
    [1, 0, 0, 0],
  ]),
  k = matrixFromRows([
    [2, 0, 1, 1],
    [0, 0, 0, 0],
  ]),
  v = matrixFromRows([[8], [4]]);
it("preserves each stage including the causal boundary", () => {
  const { raw, scaled, masked, weights } = attentionTrace(q, k, v, {
    causal: true,
  });
  expect(matrixToRows(raw)).toEqual([
    [4, 0],
    [2, 0],
  ]);
  expect(matrixToRows(scaled)).toEqual([
    [2, 0],
    [1, 0],
  ]);
  expect(matrixToRows(masked)).toEqual([
    [2, -Infinity],
    [1, 0],
  ]);
  expect(weights.data[1]).toBe(0);
});
it.each([
  {},
  { causal: true },
  {
    causal: true,
    mask: [
      [true, true],
      [false, true],
    ],
  },
])("matches the public API exactly for %j", (options) => {
  const { weights, output } = attentionTrace(q, k, v, options);
  for (const row of matrixToRows(weights))
    expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 14);
  expect({ weights, output }).toEqual(
    scaledDotProductAttention(q, k, v, options),
  );
});
