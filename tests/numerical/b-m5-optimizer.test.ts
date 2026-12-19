import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  adamwStep,
  clipGlobalNorm,
  createAdamWState,
  learningRate,
  type AdamWHyper,
} from "../../src/numerics/optimizer";
import {
  at,
  loadFixture,
  m5Schema,
  maxAbsDiff,
  maxRelDiff,
} from "../helpers/b-num-fixtures";

const fixture = loadFixture("m5-training-bugzoo", m5Schema);
const FC = { seed: 20261220, numRuns: 150 } as const;

interface Variant {
  coupledL2: boolean;
  biasCorrection: boolean;
}

/** Plain scalar re-derivation, used to build deliberately wrong variants. */
function referenceTrajectory(
  p0: readonly number[],
  grads: readonly (readonly number[])[],
  h: AdamWHyper,
  variant: Variant,
): number[][] {
  const p = [...p0];
  const m = p0.map(() => 0);
  const v = p0.map(() => 0);
  const out: number[][] = [];
  grads.forEach((g, step) => {
    const t = step + 1;
    for (let i = 0; i < p.length; i += 1) {
      const gi = at(g, i) + (variant.coupledL2 ? h.weightDecay * at(p, i) : 0);
      m[i] = h.beta1 * at(m, i) + (1 - h.beta1) * gi;
      v[i] = h.beta2 * at(v, i) + (1 - h.beta2) * gi * gi;
      const mh = variant.biasCorrection ? at(m, i) / (1 - h.beta1 ** t) : at(m, i);
      const vh = variant.biasCorrection ? at(v, i) / (1 - h.beta2 ** t) : at(v, i);
      const decay = variant.coupledL2 ? 0 : h.lr * h.weightDecay * at(p, i);
      p[i] = at(p, i) - decay - (h.lr * mh) / (Math.sqrt(vh) + h.eps);
    }
    out.push([...p]);
  });
  return out;
}

describe("AC-M5-01 AdamW against the NumPy fixture", () => {
  it("has decoupled decay cases and at least 10 steps in each", () => {
    expect(fixture.adamw.some((c) => c.hyper.weightDecay > 0)).toBe(true);
    for (const c of fixture.adamw) {
      expect(c.grads.length).toBe(10);
      expect(c.trajectory.length).toBe(10);
    }
  });

  for (const c of fixture.adamw) {
    it(`${c.id}: 10 steps within 1e-10`, () => {
      let params = Float64Array.from(c.params0);
      let state = createAdamWState(params.length);
      c.grads.forEach((g, step) => {
        const next = adamwStep(params, Float64Array.from(g), state, c.hyper);
        params = next.params;
        state = next.state;
        expect(state.t).toBe(step + 1);
        expect(
          maxAbsDiff(params, at(c.trajectory, step)),
          `step ${step + 1}`,
        ).toBeLessThanOrEqual(1e-10);
      });
    });

    it(`${c.id}: independent scalar derivation also reproduces the fixture`, () => {
      const traj = referenceTrajectory(c.params0, c.grads, c.hyper, {
        coupledL2: false,
        biasCorrection: true,
      });
      traj.forEach((row, step) => {
        expect(maxAbsDiff(row, at(c.trajectory, step))).toBeLessThanOrEqual(
          1e-10,
        );
      });
    });

    it(`${c.id}: the fixture separates AdamW from its common mistakes`, () => {
      const last = c.trajectory.length - 1;
      const noBias = referenceTrajectory(c.params0, c.grads, c.hyper, {
        coupledL2: false,
        biasCorrection: false,
      });
      expect(maxAbsDiff(at(noBias, last), at(c.trajectory, last))).toBeGreaterThan(
        1e-8,
      );
      if (c.hyper.weightDecay > 0) {
        const l2 = referenceTrajectory(c.params0, c.grads, c.hyper, {
          coupledL2: true,
          biasCorrection: true,
        });
        expect(maxAbsDiff(at(l2, last), at(c.trajectory, last))).toBeGreaterThan(
          1e-8,
        );
      }
    });
  }

  it("is pure: arguments and the previous state are left unchanged", () => {
    const c = at(fixture.adamw, 0);
    const params = Float64Array.from(c.params0);
    const grads = Float64Array.from(at(c.grads, 0));
    const state = createAdamWState(params.length);
    const p0 = Float64Array.from(params);
    const g0 = Float64Array.from(grads);
    const next = adamwStep(params, grads, state, c.hyper);
    expect(Array.from(params)).toEqual(Array.from(p0));
    expect(Array.from(grads)).toEqual(Array.from(g0));
    expect(state.t).toBe(0);
    expect(Array.from(state.m).every((v) => v === 0)).toBe(true);
    expect(next.state).not.toBe(state);
  });

  it("createAdamWState starts at zero", () => {
    const s = createAdamWState(4);
    expect(s.t).toBe(0);
    expect(Array.from(s.m)).toEqual([0, 0, 0, 0]);
    expect(Array.from(s.v)).toEqual([0, 0, 0, 0]);
  });

  it("weight decay shrinks a parameter that has a zero gradient", () => {
    const h: AdamWHyper = {
      lr: 0.1,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-8,
      weightDecay: 0.5,
    };
    const next = adamwStep(
      Float64Array.of(2),
      Float64Array.of(0),
      createAdamWState(1),
      h,
    );
    expect(at(Array.from(next.params), 0)).toBeCloseTo(2 * (1 - 0.1 * 0.5), 12);
  });
});

describe("AC-M5-02 warmup plus cosine schedule", () => {
  for (const c of fixture.schedule) {
    it(`${c.id}: fixture points within 1e-10 at the five required steps`, () => {
      const steps = c.points.map((p) => p.step);
      expect(steps).toEqual([
        0,
        c.warmupSteps / 2,
        c.warmupSteps,
        Math.floor((c.warmupSteps + c.totalSteps) / 2),
        c.totalSteps,
      ]);
      for (const p of c.points) {
        const got = learningRate(p.step, {
          peakLr: c.peakLr,
          warmupSteps: c.warmupSteps,
          totalSteps: c.totalSteps,
          minLr: c.minLr,
        });
        expect(Math.abs(got - p.lr), `step ${p.step}`).toBeLessThanOrEqual(1e-10);
      }
    });
  }

  it("follows the closed form for arbitrary valid inputs", () => {
    fc.assert(
      fc.property(
        fc.double({ min: 1e-6, max: 1, noNaN: true }),
        fc.integer({ min: 1, max: 200 }),
        fc.integer({ min: 1, max: 2000 }),
        fc.double({ min: 0, max: 0.5, noNaN: true }),
        fc.double({ min: 0, max: 1, noNaN: true }),
        (peak, warmup, extra, minFrac, at01) => {
          const total = warmup + extra;
          const minLr = peak * minFrac;
          const step = Math.floor(at01 * total);
          const got = learningRate(step, {
            peakLr: peak,
            warmupSteps: warmup,
            totalSteps: total,
            minLr,
          });
          const want =
            step < warmup
              ? (peak * step) / warmup
              : minLr +
                0.5 *
                  (peak - minLr) *
                  (1 + Math.cos((Math.PI * (step - warmup)) / (total - warmup)));
          expect(Math.abs(got - want)).toBeLessThanOrEqual(1e-12);
        },
      ),
      FC,
    );
  });

  it("starts at 0, peaks at the end of warmup and ends at minLr", () => {
    const c = { peakLr: 3e-4, warmupSteps: 100, totalSteps: 1000, minLr: 3e-5 };
    expect(learningRate(0, c)).toBe(0);
    expect(learningRate(100, c)).toBeCloseTo(3e-4, 15);
    expect(learningRate(1000, c)).toBeCloseTo(3e-5, 15);
    expect(learningRate(5000, c)).toBeCloseTo(3e-5, 15);
  });

  it("is non increasing after warmup and defaults minLr to 0", () => {
    const c = { peakLr: 1, warmupSteps: 10, totalSteps: 200 };
    let previous = learningRate(10, c);
    for (let s = 11; s <= 200; s += 1) {
      const lr = learningRate(s, c);
      expect(lr).toBeLessThanOrEqual(previous + 1e-15);
      previous = lr;
    }
    expect(learningRate(200, c)).toBeCloseTo(0, 15);
    expect(learningRate(110, c)).toBeCloseTo(0.5 * (1 + Math.cos(Math.PI * 100 / 190)), 12);
  });

  it("allows zero warmup and rejects invalid input", () => {
    expect(learningRate(0, { peakLr: 1, warmupSteps: 0, totalSteps: 10 })).toBe(1);
    expect(() => learningRate(1, { peakLr: 1, warmupSteps: 10, totalSteps: 10 })).toThrow(
      RangeError,
    );
    expect(() => learningRate(-1, { peakLr: 1, warmupSteps: 1, totalSteps: 10 })).toThrow(
      RangeError,
    );
    expect(() => learningRate(1, { peakLr: Number.NaN, warmupSteps: 1, totalSteps: 10 })).toThrow(
      RangeError,
    );
  });
});

describe("AC-M5-03 global norm clipping", () => {
  for (const c of fixture.clip) {
    it(`${c.id}: fixture norm and clipped values within 1e-10`, () => {
      const input = c.grads.map((g) => Float64Array.from(g));
      const out = clipGlobalNorm(input, c.maxNorm);
      expect(Math.abs(out.norm - c.norm)).toBeLessThanOrEqual(1e-10);
      c.clipped.forEach((row, i) => {
        expect(maxAbsDiff(at(out.grads, i), row)).toBeLessThanOrEqual(1e-10);
      });
    });
  }

  it("the fixture holds one clipped and one untouched case", () => {
    expect(fixture.clip.some((c) => c.norm > c.maxNorm)).toBe(true);
    expect(fixture.clip.some((c) => c.norm <= c.maxNorm)).toBe(true);
  });

  it("clips by the norm over all tensors together, for arbitrary input", () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.array(fc.double({ min: -50, max: 50, noNaN: true }), {
            minLength: 1,
            maxLength: 8,
          }),
          { minLength: 1, maxLength: 4 },
        ),
        fc.double({ min: 0.01, max: 20, noNaN: true }),
        (rows, maxNorm) => {
          const input = rows.map((r) => Float64Array.from(r));
          const copy = rows.map((r) => [...r]);
          const out = clipGlobalNorm(input, maxNorm);
          let sq = 0;
          for (const r of rows) for (const v of r) sq += v * v;
          const norm = Math.sqrt(sq);
          expect(Math.abs(out.norm - norm)).toBeLessThanOrEqual(1e-12 * Math.max(1, norm));
          const scale = norm > maxNorm ? maxNorm / norm : 1;
          rows.forEach((r, i) => {
            expect(
              maxRelDiff(
                at(out.grads, i),
                r.map((v) => v * scale),
              ),
            ).toBeLessThanOrEqual(1e-12);
            expect(Array.from(at(input, i))).toEqual(at(copy, i));
          });
        },
      ),
      FC,
    );
  });

  it("leaves all-zero gradients unchanged without NaN and rejects maxNorm <= 0", () => {
    const out = clipGlobalNorm([new Float64Array(3)], 1);
    expect(out.norm).toBe(0);
    expect(Array.from(at(out.grads, 0))).toEqual([0, 0, 0]);
    expect(() => clipGlobalNorm([Float64Array.of(1)], 0)).toThrow(RangeError);
    expect(() => clipGlobalNorm([Float64Array.of(1)], -1)).toThrow(RangeError);
  });
});
