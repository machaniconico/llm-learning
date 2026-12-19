import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import { gradeEstimate } from "../../src/domain/assessment/estimate-grader";
import {
  fitPowerLaw,
  gpuHours,
  trainingBudget,
  trainingFlops,
  type TrainingBudgetConfig,
} from "../../src/numerics/cost-models";
import {
  FERMI_TEMPLATES,
  fermiReference,
  type FermiKind,
} from "../../src/numerics/fermi";
import {
  at,
  loadFixture,
  m7Schema,
  makeRng,
  randRange,
} from "../helpers/b-num-fixtures";

const fixture = loadFixture("m7-scaling-estimation", m7Schema);
const FC = { seed: 20261220, numRuns: 150 } as const;

function near(actual: number, expected: number, tol: number): boolean {
  return Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected));
}

describe("AC-M7-01 calculator against ten fixture configurations", () => {
  it("has exactly ten distinct configurations", () => {
    expect(fixture.calculator.length).toBe(10);
    expect(new Set(fixture.calculator.map((c) => c.id)).size).toBe(10);
    const sizes = new Set(fixture.calculator.map((c) => c.config.params));
    expect(sizes.size).toBeGreaterThanOrEqual(5);
  });

  for (const c of fixture.calculator) {
    it(`${c.id}: flops, GPU hours, wall clock, cost and weight bytes`, () => {
      const got = trainingBudget(c.config);
      expect(near(got.flops, c.flops, 1e-12)).toBe(true);
      expect(near(got.gpuHours, c.gpuHours, 1e-12)).toBe(true);
      expect(near(got.wallClockHours, c.wallClockHours, 1e-12)).toBe(true);
      expect(near(got.costUsd, c.costUsd, 1e-12)).toBe(true);
      expect(near(got.weightBytes, c.weightBytes, 1e-12)).toBe(true);
      expect(near(trainingFlops(c.config.params, c.config.tokens), c.flops, 1e-12)).toBe(
        true,
      );
      expect(
        near(
          gpuHours(c.flops, c.config.peakFlopsPerGpu, c.config.utilization),
          c.gpuHours,
          1e-12,
        ),
      ).toBe(true);
    });
  }

  it("fixture rows are internally consistent with the stated formulas", () => {
    for (const c of fixture.calculator) {
      const k = c.config;
      expect(near(c.flops, 6 * k.params * k.tokens, 1e-12), c.id).toBe(true);
      expect(
        near(c.gpuHours, c.flops / (k.peakFlopsPerGpu * k.utilization) / 3600, 1e-12),
        c.id,
      ).toBe(true);
      expect(near(c.wallClockHours, c.gpuHours / k.gpuCount, 1e-12), c.id).toBe(true);
      expect(near(c.costUsd, c.gpuHours * k.pricePerGpuHour, 1e-12), c.id).toBe(true);
      expect(near(c.weightBytes, k.params * k.bytesPerParam, 1e-12), c.id).toBe(true);
    }
  });

  it("explicit configuration: 7B parameters, 140B tokens, 1024 GPUs", () => {
    const config: TrainingBudgetConfig = {
      params: 7e9,
      tokens: 140e9,
      peakFlopsPerGpu: 312e12,
      utilization: 0.4,
      gpuCount: 1024,
      pricePerGpuHour: 2.5,
      bytesPerParam: 2,
    };
    const got = trainingBudget(config);
    expect(near(got.flops, 5.88e21, 1e-12)).toBe(true);
    expect(near(got.gpuHours, (6*7e9*140e9/(312e12*0.4)/3600), 1e-9)).toBe(true);
    expect(near(got.wallClockHours, (6*7e9*140e9/(312e12*0.4)/3600) / 1024, 1e-9)).toBe(true);
    expect(near(got.costUsd, (6*7e9*140e9/(312e12*0.4)/3600) * 2.5, 1e-9)).toBe(true);
    expect(got.weightBytes).toBe(14e9);
  });

  it("rejects non positive inputs with RangeError", () => {
    const ok: TrainingBudgetConfig = {
      params: 1e9,
      tokens: 1e10,
      peakFlopsPerGpu: 1e14,
      utilization: 0.4,
      gpuCount: 8,
      pricePerGpuHour: 2,
      bytesPerParam: 2,
    };
    for (const patch of [
      { params: 0 },
      { tokens: -1 },
      { utilization: 0 },
      { gpuCount: Number.NaN },
      { peakFlopsPerGpu: Number.POSITIVE_INFINITY },
    ]) {
      expect(() => trainingBudget({ ...ok, ...patch }), JSON.stringify(patch)).toThrow(
        RangeError,
      );
    }
    expect(() => trainingFlops(-1, 5)).toThrow(RangeError);
    expect(() => gpuHours(1e18, 0, 0.4)).toThrow(RangeError);
  });
});

describe("AC-M7-02 baseline problem and estimate grading", () => {
  it("6ND for 7B parameters and 140B tokens is 5.88e21 FLOPs", () => {
    expect(near(trainingFlops(7e9, 140e9), 5.88e21, 1e-12)).toBe(true);
  });

  it("312 TFLOPS at 40 percent is about 13,088 GPU hours", () => {
    const hours = gpuHours(trainingFlops(7e9, 140e9), 312e12, 0.4);
    expect(Math.abs(hours - (6*7e9*140e9/(312e12*0.4)/3600))).toBeLessThan(1e-6);
    expect(Math.abs(hours - 13088)).toBeLessThan(1);
  });

  it("an answer of 13,000 grades correct against the reference, 2,000 does not", () => {
    const expected = gpuHours(trainingFlops(7e9, 140e9), 312e12, 0.4);
    const base = {
      expected,
      unit: "GPU-hour",
      expectedUnit: "GPU-hour",
      assumption: "312 TFLOPS, 40 percent utilisation",
    };
    expect(gradeEstimate({ ...base, answer: 13000 }).verdict).toBe("correct");
    expect(gradeEstimate({ ...base, answer: 2000 }).verdict).toBe("incorrect");
  });
});

// ---- Fermi templates -----------------------------------------------------------

type Params = Record<string, number>;

function p(params: Params, key: string): number {
  const value = params[key];
  if (value === undefined) throw new RangeError(`missing ${key}`);
  return value;
}

const FORMULAS: Record<
  FermiKind,
  { keys: string[]; unit: string; f: (x: Params) => number }
> = {
  "train-flops": {
    keys: ["n", "d"],
    unit: "FLOP",
    f: (x) => 6 * p(x, "n") * p(x, "d"),
  },
  "gpu-hours": {
    keys: ["n", "d", "peak", "util"],
    unit: "GPU-hour",
    f: (x) => (6 * p(x, "n") * p(x, "d")) / (p(x, "peak") * p(x, "util")) / 3600,
  },
  "weight-bytes": {
    keys: ["n", "bytesPerParam"],
    unit: "B",
    f: (x) => p(x, "n") * p(x, "bytesPerParam"),
  },
  "infer-flops-per-token": { keys: ["n"], unit: "FLOP", f: (x) => 2 * p(x, "n") },
  "kv-bytes": {
    keys: ["layers", "kvHeads", "headDim", "bytesPerElement", "seqLen", "batch"],
    unit: "B",
    f: (x) =>
      2 *
      p(x, "layers") *
      p(x, "kvHeads") *
      p(x, "headDim") *
      p(x, "bytesPerElement") *
      p(x, "seqLen") *
      p(x, "batch"),
  },
  "tokens-per-second-memory-bound": {
    keys: ["weightBytes", "bandwidth"],
    unit: "token/s",
    f: (x) => p(x, "bandwidth") / p(x, "weightBytes"),
  },
  "cost-usd": {
    keys: ["gpuHours", "pricePerGpuHour"],
    unit: "USD",
    f: (x) => p(x, "gpuHours") * p(x, "pricePerGpuHour"),
  },
  "wall-clock-hours": {
    keys: ["n", "d", "peak", "util", "gpuCount"],
    unit: "hour",
    f: (x) =>
      (6 * p(x, "n") * p(x, "d")) / (p(x, "peak") * p(x, "util")) / 3600 / p(x, "gpuCount"),
  },
};

const KINDS = Object.keys(FORMULAS) as FermiKind[];
const JAPANESE = /[\u3040-\u30ff\u4e00-\u9fff]/;

describe("AC-M7-03 parameterised Fermi templates", () => {
  it("has at least 30 templates with unique ids and 3 or more per kind", () => {
    expect(FERMI_TEMPLATES.length).toBeGreaterThanOrEqual(30);
    expect(new Set(FERMI_TEMPLATES.map((t) => t.id)).size).toBe(
      FERMI_TEMPLATES.length,
    );
    for (const kind of KINDS) {
      expect(FERMI_TEMPLATES.filter((t) => t.kind === kind).length, kind).toBeGreaterThanOrEqual(3);
    }
  });

  for (const t of FERMI_TEMPLATES) {
    it(`${t.id}: assumptions, unit, parameters and reference answer`, () => {
      const formula = FORMULAS[t.kind];
      expect(Object.keys(t.params).sort()).toEqual([...formula.keys].sort());
      expect(t.unit).toBe(formula.unit);
      expect(t.assumptions.length).toBeGreaterThanOrEqual(1);
      for (const a of t.assumptions) {
        expect(a.trim().length).toBeGreaterThan(0);
        expect(JAPANESE.test(a)).toBe(true);
      }
      expect(JAPANESE.test(t.titleJa)).toBe(true);
      expect(t.titleJa.includes("\u2014")).toBe(false);
      for (const v of Object.values(t.params)) {
        expect(Number.isFinite(v) && v > 0).toBe(true);
      }
      const answer = fermiReference(t);
      expect(Number.isFinite(answer) && answer > 0).toBe(true);
      expect(near(answer, formula.f(t.params), 1e-12)).toBe(true);
    });
  }

  it("recomputes from overridden parameters", () => {
    const rng = makeRng(2024);
    for (const t of FERMI_TEMPLATES) {
      const formula = FORMULAS[t.kind];
      const next: Params = {};
      for (const key of formula.keys) {
        next[key] = p(t.params, key) * randRange(rng, 0.5, 3);
      }
      expect(near(fermiReference(t, next), formula.f(next), 1e-12), t.id).toBe(true);
    }
  });

  it("rejects missing or non positive overrides", () => {
    const t = at(FERMI_TEMPLATES, 0);
    const key = at(Object.keys(t.params), 0);
    expect(() => fermiReference(t, { ...t.params, [key]: 0 })).toThrow(RangeError);
    expect(() => fermiReference(t, { ...t.params, [key]: Number.NaN })).toThrow(
      RangeError,
    );
  });
});

// ---- power law ---------------------------------------------------------------------

function independentOls(x: readonly number[], y: readonly number[]): {
  exponent: number;
  intercept: number;
} {
  const lx = x.map((v) => Math.log(v));
  const ly = y.map((v) => Math.log(v));
  const mx = lx.reduce((a, b) => a + b, 0) / lx.length;
  const my = ly.reduce((a, b) => a + b, 0) / ly.length;
  let sxy = 0;
  let sxx = 0;
  lx.forEach((v, i) => {
    sxy += (v - mx) * (at(ly, i) - my);
    sxx += (v - mx) * (v - mx);
  });
  const exponent = sxy / sxx;
  return { exponent, intercept: my - exponent * mx };
}

function column(name: string): number[] {
  return fixture.scaling.points.map((pt) => {
    const row: Record<string, unknown> = pt;
    const value = row[name];
    if (typeof value !== "number") throw new TypeError(`no numeric ${name}`);
    return value;
  });
}

describe("AC-M7-04 power law exponent on real runs", () => {
  const fit = fixture.scaling.fit;

  it("reproduces the stored exponent within 0.02", () => {
    const got = fitPowerLaw(column(fit.xColumn), column(fit.yColumn));
    expect(Math.abs(got.exponent - fit.exponent)).toBeLessThanOrEqual(0.02);
  });

  it("is ordinary least squares on log y against log x", () => {
    const x = column(fit.xColumn);
    const y = column(fit.yColumn);
    const got = fitPowerLaw(x, y);
    const own = independentOls(x, y);
    expect(Math.abs(got.exponent - own.exponent)).toBeLessThanOrEqual(1e-9);
    expect(Math.abs(got.intercept - own.intercept)).toBeLessThanOrEqual(1e-8);
    expect(Math.abs(own.exponent - fit.exponent)).toBeLessThanOrEqual(1e-10);
    expect(Math.abs(own.intercept - fit.intercept)).toBeLessThanOrEqual(1e-8);
  });

  it("recovers exact power laws for arbitrary exponents and prefactors", () => {
    fc.assert(
      fc.property(
        fc.double({ min: -1.5, max: 1.5, noNaN: true }),
        fc.double({ min: 0.01, max: 100, noNaN: true }),
        fc.array(fc.double({ min: 1, max: 1e6, noNaN: true }), {
          minLength: 3,
          maxLength: 9,
        }),
        (b, a, xs) => {
          const distinct = [...new Set(xs)].sort((m, n) => m - n);
          fc.pre(distinct.length >= 3 && at(distinct, distinct.length - 1) / at(distinct, 0) > 2);
          const ys = distinct.map((x) => a * Math.pow(x, b));
          const got = fitPowerLaw(distinct, ys);
          expect(Math.abs(got.exponent - b)).toBeLessThan(1e-8);
          expect(Math.abs(got.intercept - Math.log(a))).toBeLessThan(1e-7);
        },
      ),
      FC,
    );
  });

  it("rejects degenerate data with RangeError", () => {
    expect(() => fitPowerLaw([1], [1])).toThrow(RangeError);
    expect(() => fitPowerLaw([1, 2], [1])).toThrow(RangeError);
    expect(() => fitPowerLaw([1, 2], [1, 0])).toThrow(RangeError);
    expect(() => fitPowerLaw([-1, 2], [1, 1])).toThrow(RangeError);
    expect(() => fitPowerLaw([3, 3, 3], [1, 2, 3])).toThrow(RangeError);
  });
});
