import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  bootstrapCi,
  bootstrapCoverage,
  normalQuantile,
  pairedTest,
  requiredSampleSizePerGroup,
  standardError,
  unpairedTest,
} from "../../src/numerics/stats";
import { at, loadFixture, m8Schema, makeRng } from "../helpers/b-num-fixtures";

const fixture = loadFixture("m8-eval-statistics", m8Schema);
const FC = { seed: 20261220, numRuns: 150 } as const;

// ---- independent normal distribution (series erf, bisection quantile) ----

function erfSeries(x: number): number {
  let sum = x;
  let term = x;
  for (let n = 1; n < 300; n += 1) {
    term *= (-x * x) / n;
    sum += term / (2 * n + 1);
  }
  return (2 / Math.sqrt(Math.PI)) * sum;
}

function cdf(z: number): number {
  return 0.5 * (1 + erfSeries(z / Math.SQRT2));
}

function quantile(p: number): number {
  let lo = -7;
  let hi = 7;
  for (let i = 0; i < 100; i += 1) {
    const mid = (lo + hi) / 2;
    if (cdf(mid) < p) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

function mean(values: readonly number[]): number {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

describe("AC-M8-01 standard error", () => {
  it("SE(500, 0.80) rounds to 0.0179", () => {
    expect(standardError(0.8, 500).toFixed(4)).toBe("0.0179");
    expect(Math.abs(standardError(0.8, 500) - Math.sqrt(0.16 / 500))).toBeLessThan(
      1e-15,
    );
  });

  it("matches the fixture and sqrt(p(1-p)/n) for arbitrary inputs", () => {
    expect(
      Math.abs(standardError(fixture.se.p, fixture.se.n) - fixture.se.value),
    ).toBeLessThanOrEqual(1e-12);
    fc.assert(
      fc.property(
        fc.double({ min: 0, max: 1, noNaN: true }),
        fc.integer({ min: 1, max: 100000 }),
        (p, n) => {
          expect(Math.abs(standardError(p, n) - Math.sqrt((p * (1 - p)) / n))).toBeLessThan(
            1e-15,
          );
        },
      ),
      FC,
    );
  });

  it("is 0 at p = 0 or 1, shrinks with n, and rejects invalid input", () => {
    expect(standardError(0, 10)).toBe(0);
    expect(standardError(1, 10)).toBe(0);
    expect(standardError(0.5, 400)).toBeCloseTo(standardError(0.5, 100) / 2, 15);
    expect(() => standardError(-0.1, 10)).toThrow(RangeError);
    expect(() => standardError(1.1, 10)).toThrow(RangeError);
    expect(() => standardError(0.5, 0)).toThrow(RangeError);
    expect(() => standardError(0.5, 2.5)).toThrow(RangeError);
    expect(() => standardError(Number.NaN, 10)).toThrow(RangeError);
  });
});

describe("AC-M8 normal quantile", () => {
  it("matches the fixture within 1e-9", () => {
    for (const row of fixture.normalQuantile) {
      expect(Math.abs(normalQuantile(row.p) - row.z), String(row.p)).toBeLessThanOrEqual(
        1e-9,
      );
    }
  });

  it("agrees with an independent bisection on the series CDF", () => {
    for (const p of [0.0005, 0.01, 0.05, 0.2, 0.5, 0.8, 0.9, 0.975, 0.995, 0.9995]) {
      expect(Math.abs(normalQuantile(p) - quantile(p)), String(p)).toBeLessThanOrEqual(
        1e-9,
      );
    }
    expect(Math.abs(normalQuantile(0.975) - 1.959963984540054)).toBeLessThan(1e-9);
    expect(Math.abs(normalQuantile(0.8) - 0.8416212335729143)).toBeLessThan(1e-9);
  });

  it("is odd around one half and rejects the endpoints", () => {
    expect(Math.abs(normalQuantile(0.5))).toBeLessThan(1e-12);
    expect(Math.abs(normalQuantile(0.3) + normalQuantile(0.7))).toBeLessThan(1e-9);
    expect(() => normalQuantile(0)).toThrow(RangeError);
    expect(() => normalQuantile(1)).toThrow(RangeError);
    expect(() => normalQuantile(Number.NaN)).toThrow(RangeError);
  });
});

describe("AC-M8-03 paired and unpaired tests on the correlated data", () => {
  const d = fixture.paired;

  it("the stored data are 0/1 outcomes on shared items", () => {
    expect(d.a.length).toBe(d.n);
    expect(d.b.length).toBe(d.n);
    expect(Math.abs(mean(d.a) - d.accuracyA)).toBeLessThan(1e-12);
    expect(Math.abs(mean(d.b) - d.accuracyB)).toBeLessThan(1e-12);
  });

  it("the unpaired z and p-value equal the NumPy values", () => {
    const got = unpairedTest(d.a, d.b);
    expect(Math.abs(got.z - d.unpaired.z)).toBeLessThanOrEqual(1e-10);
    expect(Math.abs(got.pValue - d.unpaired.pValue)).toBeLessThanOrEqual(1e-7);
  });

  it("the McNemar statistic and p-value equal the NumPy values", () => {
    const got = pairedTest(d.a, d.b);
    expect(got.n01).toBe(d.paired.n01);
    expect(got.n10).toBe(d.paired.n10);
    expect(Math.abs(got.statistic - d.paired.statistic)).toBeLessThanOrEqual(1e-10);
    expect(Math.abs(got.pValue - d.paired.pValue)).toBeLessThanOrEqual(1e-7);
  });

  it("unpaired is not significant and paired is significant at two sided 5%", () => {
    expect(unpairedTest(d.a, d.b).pValue).toBeGreaterThanOrEqual(0.05);
    expect(pairedTest(d.a, d.b).pValue).toBeLessThan(0.05);
  });

  it("counts discordant items from the raw data", () => {
    let n01 = 0;
    let n10 = 0;
    d.a.forEach((x, i) => {
      const y = at(d.b, i);
      if (x === 0 && y === 1) n01 += 1;
      if (x === 1 && y === 0) n10 += 1;
    });
    expect(pairedTest(d.a, d.b)).toMatchObject({ n01, n10 });
    expect(n01 + n10).toBeGreaterThan(0);
  });

  it("reproduces closed form constants: erfc(2), P(|Z|>1), P(|Z|>2), P(|Z|>3)", () => {
    const a = [...Array<number>(60).fill(1), ...Array<number>(40).fill(0)];
    const b = [...Array<number>(40).fill(1), ...Array<number>(60).fill(0)];
    const u = unpairedTest(a, b);
    expect(Math.abs(u.z - 2 * Math.SQRT2)).toBeLessThan(1e-10);
    expect(Math.abs(u.pValue - 0.004677734981047266)).toBeLessThan(1e-9);
    const cases: [number, number][] = [
      [1, 0.3173105078629141],
      [4, 0.04550026389635842],
      [9, 0.0026997960632601866],
    ];
    for (const [count, expected] of cases) {
      const zeros = Array<number>(count).fill(0);
      const ones = Array<number>(count).fill(1);
      const got = pairedTest(zeros, ones);
      expect(got.statistic).toBeCloseTo(count, 12);
      expect(Math.abs(got.pValue - expected)).toBeLessThan(1e-9);
    }
  });

  it("is symmetric in the pair order and rejects invalid input", () => {
    const x = pairedTest(d.a, d.b);
    const y = pairedTest(d.b, d.a);
    expect(Math.abs(x.statistic - y.statistic)).toBeLessThan(1e-12);
    expect(Math.abs(x.pValue - y.pValue)).toBeLessThan(1e-12);
    expect(() => pairedTest([0, 1], [0])).toThrow(RangeError);
    expect(() => pairedTest([0, 2], [1, 1])).toThrow(RangeError);
    expect(() => pairedTest([1, 0], [1, 0])).toThrow(RangeError);
    expect(() => unpairedTest([], [1])).toThrow(RangeError);
  });
});

describe("AC-M8-04 power and sample size", () => {
  it("p 0.8, 2 point difference, power 80%, alpha 5% is about 6,300 per group", () => {
    const n = requiredSampleSizePerGroup({
      p: 0.8,
      delta: 0.02,
      alpha: 0.05,
      power: 0.8,
    });
    expect(Number.isInteger(n)).toBe(true);
    expect(n).toBeGreaterThanOrEqual(6300 * 0.95);
    expect(n).toBeLessThanOrEqual(6300 * 1.05);
    const fixed = fixture.power.find(
      (r) => r.p === 0.8 && r.delta === 0.02 && r.alpha === 0.05 && r.power === 0.8,
    );
    expect(fixed?.perGroup).toBe(n);
  });

  it("equals the fixture integer and an independent formula for every case", () => {
    for (const row of fixture.power) {
      const got = requiredSampleSizePerGroup(row);
      expect(got, JSON.stringify(row)).toBe(row.perGroup);
      const own = Math.ceil(
        ((quantile(1 - row.alpha / 2) + quantile(row.power)) ** 2 *
          2 *
          row.p *
          (1 - row.p)) /
          row.delta ** 2,
      );
      expect(Math.abs(own - row.perGroup)).toBeLessThanOrEqual(1);
    }
  });

  it("grows with a smaller difference and with higher power", () => {
    fc.assert(
      fc.property(
        fc.double({ min: 0.3, max: 0.9, noNaN: true }),
        fc.double({ min: 0.01, max: 0.1, noNaN: true }),
        (p, delta) => {
          const base = { p, delta, alpha: 0.05, power: 0.8 };
          const n0 = requiredSampleSizePerGroup(base);
          expect(requiredSampleSizePerGroup({ ...base, delta: delta / 2 })).toBeGreaterThan(n0);
          expect(requiredSampleSizePerGroup({ ...base, power: 0.9 })).toBeGreaterThan(n0);
          expect(requiredSampleSizePerGroup({ ...base, alpha: 0.01 })).toBeGreaterThan(n0);
        },
      ),
      FC,
    );
  });

  it("rejects invalid input with RangeError", () => {
    const ok = { p: 0.8, delta: 0.02, alpha: 0.05, power: 0.8 };
    for (const patch of [
      { p: 0 },
      { p: 1 },
      { delta: 0 },
      { alpha: 0 },
      { alpha: 1 },
      { power: 1 },
      { power: Number.NaN },
    ]) {
      expect(() => requiredSampleSizePerGroup({ ...ok, ...patch }), JSON.stringify(patch)).toThrow(
        RangeError,
      );
    }
  });
});

describe("AC-M8-02 bootstrap confidence intervals", () => {
  const data = [...Array<number>(80).fill(1), ...Array<number>(20).fill(0)];

  it("is deterministic per seed and contains the sample mean", () => {
    const a = bootstrapCi(data, { resamples: 500, seed: 3 });
    const b = bootstrapCi(data, { resamples: 500, seed: 3 });
    expect(a).toEqual(b);
    expect(Math.abs(a.mean - 0.8)).toBeLessThan(1e-12);
    expect(a.lower).toBeLessThanOrEqual(a.mean);
    expect(a.upper).toBeGreaterThanOrEqual(a.mean);
    expect(a.lower).toBeGreaterThan(0.6);
    expect(a.upper).toBeLessThan(0.95);
  });

  it("agrees with the normal approximation to within 2 SE of the ends", () => {
    const ci = bootstrapCi(data, { resamples: 4000, seed: 11 });
    const se = standardError(0.8, 100);
    expect(Math.abs(ci.lower - (0.8 - 1.96 * se))).toBeLessThan(0.02);
    expect(Math.abs(ci.upper - (0.8 + 1.96 * se))).toBeLessThan(0.02);
  });

  it("widens with confidence and narrows with more data", () => {
    const base = bootstrapCi(data, { resamples: 1000, seed: 5 });
    const wide = bootstrapCi(data, { resamples: 1000, seed: 5, confidence: 0.99 });
    expect(wide.upper - wide.lower).toBeGreaterThanOrEqual(base.upper - base.lower);
    const bigger = [...Array<number>(800).fill(1), ...Array<number>(200).fill(0)];
    const narrow = bootstrapCi(bigger, { resamples: 1000, seed: 5 });
    expect(narrow.upper - narrow.lower).toBeLessThan(base.upper - base.lower);
  });

  it("different seeds give different resamples", () => {
    const rng = makeRng(61);
    const continuous = Array.from({ length: 50 }, () => rng() * 10);
    const a = bootstrapCi(continuous, { resamples: 200, seed: 1 });
    const b = bootstrapCi(continuous, { resamples: 200, seed: 2 });
    expect(a.lower !== b.lower || a.upper !== b.upper).toBe(true);
  });

  it("rejects invalid input with RangeError", () => {
    expect(() => bootstrapCi([], { resamples: 10, seed: 1 })).toThrow(RangeError);
    expect(() => bootstrapCi(data, { resamples: 0, seed: 1 })).toThrow(RangeError);
    expect(() => bootstrapCi(data, { resamples: 10, seed: 1, confidence: 1 })).toThrow(
      RangeError,
    );
    expect(() => bootstrapCi([1, Number.NaN], { resamples: 10, seed: 1 })).toThrow(
      RangeError,
    );
  });

  it("the fixture coverage over 2,000 simulations is within 0.93 to 0.97", () => {
    const b = fixture.bootstrap;
    expect(b.coverage).toBeGreaterThanOrEqual(0.93);
    expect(b.coverage).toBeLessThanOrEqual(0.97);
    expect(b.n).toBeLessThanOrEqual(500);
    expect(b.resamples).toBeLessThanOrEqual(500);
  });

  it(
    "TS coverage with the fixture configuration is within 0.93 to 0.97 and repeatable",
    () => {
      const b = fixture.bootstrap;
      const config = {
        trueP: b.trueP,
        n: b.n,
        simulations: 2000,
        resamples: b.resamples,
        confidence: 0.95,
        seed: b.seed,
      };
      const first = bootstrapCoverage(config);
      const second = bootstrapCoverage(config);
      expect(first).toBe(second);
      expect(first).toBeGreaterThanOrEqual(0.93);
      expect(first).toBeLessThanOrEqual(0.97);
    },
    180_000,
  );
});
