import { expect, it } from "vitest";
import {
  bootstrapTrace,
  bootstrapCoverage,
  bootstrapCi,
} from "../../src/numerics/stats";
const config = {
  n: 20,
  trueP: 0.5,
  simulations: 12,
  resamples: 500,
  confidence: 0.95,
  seed: 7,
};
it("preserves the seeded simulation stream across trace and coverage", () => {
  const trace = bootstrapTrace(config);
  expect(trace.intervals).toHaveLength(config.simulations);
  expect(bootstrapTrace(config)).toEqual(trace);
  expect(bootstrapTrace({ ...config, simulations: 3 }).intervals).toEqual(
    trace.intervals.slice(0, 3),
  );
  expect(trace.coverage).toBe(bootstrapCoverage(config));
  expect(trace.coverage).toBe(
    trace.intervals.filter((i) => i.covered).length / config.simulations,
  );
  for (const i of trace.intervals)
    expect(i.covered).toBe(i.lower <= config.trueP && config.trueP <= i.upper);
});
it("includes the true value at a closed endpoint", () => {
  const c = { ...config, trueP: 1 };
  const ci = bootstrapCi(Array(c.n).fill(1), c);
  expect(bootstrapTrace(c).intervals[0]).toEqual({ ...ci, covered: true });
});
