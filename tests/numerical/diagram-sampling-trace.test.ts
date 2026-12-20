import { expect, it } from "vitest";
import {
  samplingTrace,
  probabilities,
  kvCacheOpCounts,
  kvSimulation,
} from "../../src/numerics/sampling";
import {
  adamwStep,
  createAdamWState,
  clipGlobalNorm,
  learningRate,
} from "../../src/numerics/optimizer";
import { lessonValue } from "../../src/numerics/lesson-math";
import { adamWExample } from "../../src/components/diagrams/m5/AdamWUpdate";

it("selects the first maximum at zero temperature", () => {
  const trace = samplingTrace([-Infinity, 3, 3, 0], 0, 2, 0.5);
  expect(trace.afterTemperature).toEqual([0, 1, 0, 0]);
  expect(trace.afterTopP).toEqual(trace.afterTemperature);
});
it.each([
  [1, 0, 1],
  [2, 3, 0.8],
  [0.2, 1, 0.01],
  [0, 6, 1],
  [1e-320, 2, 0.9],
] as const)("matches each distribution at T=%s k=%s p=%s", (t, k, p) => {
  const logits = [1, -Infinity, 2, 2, -3];
  const trace = samplingTrace(logits, t, k, p);
  expect(trace.logits).toEqual([1, -Infinity, 2, 2, -3]);
  expect(trace.original).toEqual(probabilities(logits, 1, 0, 1));
  expect(trace.afterTemperature).toEqual(probabilities(logits, t, 0, 1));
  expect(trace.afterTopK).toEqual(probabilities(logits, t, k, 1));
  expect(trace.afterTopP).toEqual(probabilities(logits, t, k, p));
  for (const dist of [
    trace.original,
    trace.afterTemperature,
    trace.afterTopK,
    trace.afterTopP,
  ]) {
    expect(dist.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 14);
    expect(dist.every((v) => v >= 0 && v <= 1)).toBe(true);
  }
});
it("renormalizes before the inclusive nucleus cutoff and orders ties by index", () => {
  const trace = samplingTrace([0, 1, 1, 1, 1, 1], 1, 4, 0.5);
  expect(trace.ranked).toEqual([1, 2, 3, 4, 5, 0]);
  expect(trace.excludedByK).toEqual([5, 0]);
  expect(trace.topKOrder).toEqual([1, 2, 3, 4]);
  expect(trace.cumulative).toEqual([0.25, 0.5, 0.75, 1]);
  expect(trace.excludedByP).toEqual([3, 4]);
  expect(trace.afterTopP).toEqual([0, 0.5, 0.5, 0, 0, 0]);
});
it("clips the lesson vector without rotating it", () => {
  const input = { g: [3, 4], max: 2.5 };
  const result = clipGlobalNorm([Float64Array.from(input.g)], input.max);
  expect(result.norm).toBe(5);
  expect(result.norm).toBe(lessonValue("norm", input));
  expect(result.grads[0]).toEqual(Float64Array.of(1.5, 2));
  expect(lessonValue("clip", input)).toBe(1.5);
});
it("replays the diagram state through warmup and cosine decay", () => {
  let state = createAdamWState(1);
  let params = Float64Array.of(1);
  for (const [i, g] of [2, 1, -1, -2, 1, 2, -1, 1].entries()) {
    const lr = learningRate(i + 1, {
      peakLr: 0.1,
      warmupSteps: 4,
      totalSteps: 8,
      minLr: 0.01,
    });
    const example = adamWExample(i + 1);
    expect(example.before).toBe(params[0]);
    expect(example.decayed).toBe(params[0]! - lr * 0.1 * params[0]!);
    const next = adamwStep(params, Float64Array.of(g), state, {
      lr,
      beta1: 0.9,
      beta2: 0.999,
      weightDecay: 0.1,
      eps: 1e-8,
    });
    params = next.params;
    state = next.state;
    expect(example.state).toEqual(state);
    expect(example.weight).toBe(params[0]);
  }
});
it("counts processed positions and stored bytes separately", () => {
  expect(kvCacheOpCounts(4)).toEqual({ withoutCache: 10, withCache: 4 });
  expect(kvSimulation(4, 4, 32, 4096)).toEqual({
    withoutCache: 10,
    withCache: 4,
    bytes: 2097152,
  });
});
