import { expect, it } from "vitest";
import {
  standardError,
  pairedCounts,
  pairedTest,
} from "../../src/numerics/stats";
import {
  capstoneDivergence,
  CAPSTONE_DIVERGENCE_LIMIT,
} from "../../src/domain/assessment/capstone-schema";
it("halves the standard error at four times the sample size", () => {
  expect(standardError(0.5, 100)).toBe(0.05);
  expect(standardError(0.5, 400)).toBe(0.025);
});
it("counts all outcomes with A as the first bit", () => {
  const a = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    b = [1, 0, 0, 1, 1, 1, 0, 0, 0, 0];
  const counts = pairedCounts(a, b);
  expect(counts).toEqual({ n11: 1, n10: 2, n01: 3, n00: 4 });
  expect(pairedTest(a, b)).toMatchObject({
    n10: counts.n10,
    n01: counts.n01,
    statistic: 0.2,
  });
  expect(pairedCounts(a, a)).toEqual({ n11: 3, n10: 0, n01: 0, n00: 7 });
  expect(() => pairedTest(a, a)).toThrow(/不一致/);
  expect(() => pairedCounts(a, [1])).toThrow();
  expect(() => pairedCounts([0], [2])).toThrow();
});
it("keeps the exact capstone boundary inclusive in both directions", () => {
  expect(CAPSTONE_DIVERGENCE_LIMIT).toBe(1.5);
  for (const [a, b] of [
    [8, 12],
    [12, 8],
    [0.7, 1.05],
  ] as const)
    expect(capstoneDivergence(a, b)).toEqual({ required: false, ratio: "1.5" });
  expect(capstoneDivergence(8, 12.000000000000002).required).toBe(true);
});
