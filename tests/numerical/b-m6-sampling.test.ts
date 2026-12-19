import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import { formatBytesIEC, kvCacheBytes } from "../../src/numerics/cost-models";
import { kvCacheOpCounts, probabilities } from "../../src/numerics/sampling";
import { referenceForward } from "../helpers/b-num-gpt-ref";
import {
  at,
  loadFixture,
  m6Schema,
  makeRng,
  maxAbsDiff,
  randInt,
  randRange,
} from "../helpers/b-num-fixtures";

const fixture = loadFixture("m6-sampling-kvcache", m6Schema);
const FC = { seed: 20261220, numRuns: 300 } as const;

// ---- independent oracle -----------------------------------------------------

function softmaxOf(values: readonly number[]): number[] {
  const top = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - top));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

function renormalise(values: readonly number[], keep: Set<number>): number[] {
  const masked = values.map((v, i) => (keep.has(i) ? v : 0));
  const total = masked.reduce((a, b) => a + b, 0);
  return masked.map((v) => v / total);
}

function byProbability(values: readonly number[], among: Iterable<number>): number[] {
  return [...among].sort((i, j) => at(values, j) - at(values, i) || i - j);
}

function afterTopK(logits: readonly number[], temperature: number, k: number): number[] {
  const probs = softmaxOf(logits.map((l) => l / temperature));
  if (k <= 0 || k >= logits.length) return probs;
  const keep = new Set(byProbability(probs, probs.keys()).slice(0, k));
  return renormalise(probs, keep);
}

function oracle(
  logits: readonly number[],
  temperature: number,
  k: number,
  p: number,
): number[] {
  if (temperature === 0) {
    const best = logits.indexOf(Math.max(...logits));
    return logits.map((_, i) => (i === best ? 1 : 0));
  }
  const q = afterTopK(logits, temperature, k);
  if (p >= 1) return q;
  const kept = new Set<number>();
  let cumulative = 0;
  for (const i of byProbability(q, q.keys())) {
    if (at(q, i) === 0) break;
    kept.add(i);
    cumulative += at(q, i);
    if (cumulative >= p) break;
  }
  return renormalise(q, kept);
}

const logitsArb = fc.array(fc.double({ min: -8, max: 8, noNaN: true }), {
  minLength: 2,
  maxLength: 12,
});

describe("AC-M6-01 fixture distributions within 1e-12", () => {
  for (const c of fixture.sampling) {
    it(`${c.id}`, () => {
      const got = probabilities(c.logits, c.temperature, c.topK, c.topP);
      expect(maxAbsDiff(got, c.probs)).toBeLessThanOrEqual(1e-12);
      expect(Math.abs(got.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-12);
    });
  }

  it("the fixture exercises temperature, top-k, top-p and their combination", () => {
    const rows = fixture.sampling;
    expect(rows.some((r) => r.temperature !== 1 && r.topK === 0 && r.topP === 1)).toBe(true);
    expect(rows.some((r) => r.topK > 0 && r.topP === 1)).toBe(true);
    expect(rows.some((r) => r.topK === 0 && r.topP < 1)).toBe(true);
    expect(rows.some((r) => r.topK > 0 && r.topP < 1 && r.temperature !== 1)).toBe(true);
    expect(rows.some((r) => r.topK === 0 && r.topP === 1 && r.temperature === 1)).toBe(true);
  });

  it("the independent oracle reproduces the fixture too", () => {
    for (const c of fixture.sampling) {
      expect(
        maxAbsDiff(oracle(c.logits, c.temperature, c.topK, c.topP), c.probs),
        c.id,
      ).toBeLessThanOrEqual(1e-12);
    }
  });
});

describe("AC-M6-02 properties (seeded)", () => {
  it("equals the oracle, sums to 1 and has no negative entries", () => {
    fc.assert(
      fc.property(
        logitsArb,
        fc.double({ min: 0.05, max: 3, noNaN: true }),
        fc.nat({ max: 14 }),
        fc.double({ min: 0.02, max: 1, noNaN: true }),
        (logits, temperature, k, p) => {
          const got = probabilities(logits, temperature, k, p);
          expect(got.length).toBe(logits.length);
          expect(got.every((v) => v >= 0 && Number.isFinite(v))).toBe(true);
          expect(Math.abs(got.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-12);
          expect(maxAbsDiff(got, oracle(logits, temperature, k, p))).toBeLessThanOrEqual(
            1e-12,
          );
        },
      ),
      FC,
    );
  });

  it("top-k keeps at most k entries", () => {
    fc.assert(
      fc.property(logitsArb, fc.integer({ min: 1, max: 6 }), (logits, k) => {
        const got = probabilities(logits, 1, k, 1);
        expect(got.filter((v) => v > 0).length).toBeLessThanOrEqual(k);
      }),
      FC,
    );
  });

  it("top-p keeps the minimal prefix whose cumulative mass reaches p", () => {
    fc.assert(
      fc.property(
        logitsArb,
        fc.double({ min: 0.05, max: 3, noNaN: true }),
        fc.nat({ max: 14 }),
        fc.double({ min: 0.02, max: 0.98, noNaN: true }),
        (logits, temperature, k, p) => {
          const q = afterTopK(logits, temperature, k);
          const got = probabilities(logits, temperature, k, p);
          const keptIdx = byProbability(
            q,
            [...got.keys()].filter((i) => at(got, i) > 0),
          );
          const mass = keptIdx.reduce((s, i) => s + at(q, i), 0);
          expect(mass).toBeGreaterThanOrEqual(p - 1e-12);
          const smallest = at(keptIdx, keptIdx.length - 1);
          expect(mass - at(q, smallest)).toBeLessThan(p + 1e-12);
          const support = new Set(keptIdx);
          const bigger = [...q.keys()].filter((i) => !support.has(i) && at(q, i) > 0);
          for (const i of bigger) {
            expect(at(q, i)).toBeLessThanOrEqual(at(q, smallest) + 1e-15);
          }
        },
      ),
      FC,
    );
  });

  it("temperature 0 and a tiny temperature give the argmax", () => {
    const rng = makeRng(8);
    for (let trial = 0; trial < 50; trial += 1) {
      const n = randInt(rng, 2, 10);
      const logits = Array.from({ length: n }, (_, i) => i * 0.7 + rng() * 0.1);
      const shuffled = [...logits].sort(() => rng() - 0.5);
      const best = shuffled.indexOf(Math.max(...shuffled));
      const hard = probabilities(shuffled, 0, 0, 1);
      expect(hard[best]).toBe(1);
      expect(hard.reduce((a, b) => a + b, 0)).toBe(1);
      const soft = probabilities(shuffled, 1e-3, 0, 1);
      expect(maxAbsDiff(soft, hard)).toBeLessThanOrEqual(1e-12);
    }
  });

  it("high temperature approaches uniform and low temperature sharpens", () => {
    const logits = [2, 1, 0, -1];
    const flat = probabilities(logits, 1e6, 0, 1);
    expect(maxAbsDiff(flat, [0.25, 0.25, 0.25, 0.25])).toBeLessThan(1e-5);
    const warm = at(probabilities(logits, 1, 0, 1), 0);
    const cold = at(probabilities(logits, 0.5, 0, 1), 0);
    expect(cold).toBeGreaterThan(warm);
  });
});

describe("AC-M6 definitions and edge cases", () => {
  it("temperature 1 without filters is the plain softmax", () => {
    const rng = makeRng(5);
    for (let i = 0; i < 20; i += 1) {
      const logits = Array.from({ length: randInt(rng, 2, 9) }, () => randRange(rng, -5, 5));
      expect(maxAbsDiff(probabilities(logits, 1, 0, 1), softmaxOf(logits))).toBeLessThanOrEqual(
        1e-12,
      );
    }
  });

  it("is stable for very large logits and gives 0 to -Infinity", () => {
    const big = probabilities([1000, 1001], 1, 0, 1);
    expect(big.every(Number.isFinite)).toBe(true);
    expect(Math.abs(at(big, 1) - 1 / (1 + Math.exp(-1)))).toBeLessThan(1e-12);
    const masked = probabilities([0, Number.NEGATIVE_INFINITY, 0], 1, 0, 1);
    expect(maxAbsDiff(masked, [0.5, 0, 0.5])).toBeLessThanOrEqual(1e-15);
    expect(at(masked, 1)).toBe(0);
  });

  it("ties keep the lower index first", () => {
    expect(
      maxAbsDiff(probabilities([1, 1, 1], 1, 2, 1), [0.5, 0.5, 0]),
    ).toBeLessThanOrEqual(1e-15);
    expect(
      maxAbsDiff(probabilities([1, 1, 1, 1], 1, 0, 0.5), [0.5, 0.5, 0, 0]),
    ).toBeLessThanOrEqual(1e-15);
    expect(probabilities([0, 0, 0], 0, 0, 1)).toEqual([1, 0, 0]);
  });

  it("k = 0, k >= n and p = 1 disable the filters", () => {
    const logits = [0.3, -0.2, 1.1, 0.4];
    const plain = probabilities(logits, 1, 0, 1);
    expect(maxAbsDiff(probabilities(logits, 1, 4, 1), plain)).toBeLessThan(1e-14);
    expect(maxAbsDiff(probabilities(logits, 1, 10, 1), plain)).toBeLessThan(
      1e-14,
    );
  });

  it("a single dominant token survives every p", () => {
    expect(
      maxAbsDiff(probabilities([10, 0, 0], 1, 0, 0.01), [1, 0, 0]),
    ).toBeLessThanOrEqual(1e-15);
  });

  it("rejects invalid input with RangeError", () => {
    expect(() => probabilities([], 1, 0, 1)).toThrow(RangeError);
    expect(() => probabilities([1, Number.NaN], 1, 0, 1)).toThrow(RangeError);
    expect(() => probabilities([1, 2], -1, 0, 1)).toThrow(RangeError);
    expect(() => probabilities([1, 2], Number.POSITIVE_INFINITY, 0, 1)).toThrow(RangeError);
    expect(() => probabilities([1, 2], 1, -1, 1)).toThrow(RangeError);
    expect(() => probabilities([1, 2], 1, 1.5, 1)).toThrow(RangeError);
    expect(() => probabilities([1, 2], 1, 0, 0)).toThrow(RangeError);
    expect(() => probabilities([1, 2], 1, 0, 1.01)).toThrow(RangeError);
  });

  it("does not modify its input array", () => {
    const logits = Object.freeze([0.2, 0.9, -1]) as unknown as number[];
    expect(() => probabilities(logits, 0.7, 2, 0.9)).not.toThrow();
  });
});

describe("AC-M6-03 KV cache counters and the 2 GiB estimate", () => {
  it("reads T(T+1)/2 without cache against T with cache", () => {
    for (const t of [1, 2, 3, 10, 64, 4096]) {
      expect(kvCacheOpCounts(t)).toEqual({
        withoutCache: (t * (t + 1)) / 2,
        withCache: t,
      });
    }
    for (const row of fixture.counters) {
      expect(kvCacheOpCounts(row.seqLen)).toEqual({
        withoutCache: row.withoutCache,
        withCache: row.withCache,
      });
    }
  });

  it("rejects non positive or fractional lengths", () => {
    for (const bad of [0, -3, 2.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => kvCacheOpCounts(bad), String(bad)).toThrow(RangeError);
    }
  });

  it("L=32, d=4096, no GQA, fp16, 4096 tokens is 2,147,483,648 bytes", () => {
    const bytes = kvCacheBytes(
      {
        variant: "mha",
        layers: 32,
        dModel: 4096,
        numHeads: 32,
        headDim: 128,
        bytesPerElement: 2,
      },
      { batch: 1, seqLen: 4096 },
    );
    expect(bytes).toBe(2_147_483_648);
    expect(formatBytesIEC(bytes)).toBe("2.00 GiB");
    expect(bytes).toBe(2 * 32 * 4096 * 2 * 4096);
  });
});

describe("AC-M6-04 decoding fixture is a true full recomputation", () => {
  it("each stored step equals an independent float64 forward within 1e-8", () => {
    const trace = fixture.kvTrace;
    const row = at(trace.tokens, 0);
    const full = referenceForward(trace.config.numHeads, trace.params, row);
    const stored = at(trace.logits, 0);
    expect(stored.length).toBe(row.length);
    for (let t = 0; t < row.length; t += 1) {
      const prefix = referenceForward(
        trace.config.numHeads,
        trace.params,
        row.slice(0, t + 1),
      );
      expect(maxAbsDiff(at(stored, t), at(prefix, t)), `step ${t}`).toBeLessThanOrEqual(1e-8);
      expect(maxAbsDiff(at(prefix, t), at(full, t))).toBeLessThanOrEqual(1e-9);
    }
    expect(row.length).toBeGreaterThanOrEqual(6);
  });
});
