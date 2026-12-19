import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { matrixFromRows } from "../../src/numerics/matrix";
import {
  applyRope,
  ropeDecayCurve,
  ropeFrequency,
  ropeHelixPoint,
} from "../../src/numerics/rope";
import { loadM3Fixture } from "../helpers/fixtures";
import { maxAbsDiffRows, rowOf } from "../helpers/numeric";
import { mulberry32, randomRows } from "../helpers/rng";

const fixture = loadM3Fixture();

function dot(a: number[], b: number[]): number {
  return a.reduce((sum, value, i) => sum + value * (b[i] as number), 0);
}

function norm(a: number[]): number {
  return Math.sqrt(dot(a, a));
}

describe("RoPE frequencies", () => {
  it("follows base^(-2i/d)", () => {
    expect(ropeFrequency(0, 128)).toBe(1);
    expect(ropeFrequency(0, 128, 500)).toBe(1);
    expect(ropeFrequency(1, 4, 10_000)).toBeCloseTo(0.01, 15);
    expect(ropeFrequency(63, 128)).toBeCloseTo(10_000 ** (-126 / 128), 15);
    expect(ropeFrequency(2, 8, 100)).toBeCloseTo(100 ** -0.5, 15);
  });

  it("uses 10000 as the default base", () => {
    expect(ropeFrequency(5, 16)).toBe(ropeFrequency(5, 16, 10_000));
  });
});

describe("RoPE rotation agrees with NumPy (<= 1e-10)", () => {
  it("matches every fixture case", () => {
    expect(fixture.rope.length).toBeGreaterThanOrEqual(3);
    expect(Math.max(...fixture.rope.flatMap((c) => c.positions))).toBeGreaterThanOrEqual(512);
    for (const c of fixture.rope) {
      const out = applyRope(matrixFromRows(c.x), c.positions, c.base);
      expect(maxAbsDiffRows(out, c.output), c.id).toBeLessThanOrEqual(1e-10);
    }
  });

  it("rotates adjacent pairs counter-clockwise: (1, 0) at m=1, i=0 gives (cos 1, sin 1)", () => {
    const out = applyRope(matrixFromRows([[1, 0, 0, 0]]), [1]);
    expect(out.data[0]).toBeCloseTo(Math.cos(1), 14);
    expect(out.data[1]).toBeCloseTo(Math.sin(1), 14);
    expect(out.data[2]).toBe(0);
    expect(out.data[3]).toBe(0);
  });

  it("rotates the second pair by m * base^(-2/d)", () => {
    const theta = 10_000 ** (-2 / 4);
    const out = applyRope(matrixFromRows([[0, 0, 1, 0]]), [30]);
    expect(out.data[2]).toBeCloseTo(Math.cos(30 * theta), 13);
    expect(out.data[3]).toBeCloseTo(Math.sin(30 * theta), 13);
  });

  it("is the identity at position zero", () => {
    const next = mulberry32(3);
    const rows = randomRows(next, 4, 8);
    const out = applyRope(matrixFromRows(rows), [0, 0, 0, 0]);
    expect(maxAbsDiffRows(out, rows)).toBeLessThanOrEqual(1e-15);
  });

  it("rejects odd widths and mismatched position counts", () => {
    expect(() => applyRope(matrixFromRows([[1, 2, 3]]), [0])).toThrow(RangeError);
    expect(() => applyRope(matrixFromRows([[1, 2]]), [0, 1])).toThrow(RangeError);
  });
});

describe("RoPE invariants", () => {
  it("preserves each row's norm within 1e-12 for positions up to 512", () => {
    fc.assert(
      fc.property(
        fc.record({
          seed: fc.integer({ min: 0, max: 1_000_000 }),
          dim: fc.constantFrom(2, 8, 64, 128),
          m: fc.integer({ min: 0, max: 512 }),
        }),
        ({ seed, dim, m }) => {
          const rows = randomRows(mulberry32(seed), 1, dim);
          const out = applyRope(matrixFromRows(rows), [m]);
          const before = norm(rows[0] as number[]);
          const after = norm(rowOf(out, 0));
          expect(Math.abs(after - before)).toBeLessThanOrEqual(1e-12);
        },
      ),
      { seed: 2026, numRuns: 300 },
    );
  });

  it("makes the inner product depend only on m - n (<= 1e-10)", () => {
    fc.assert(
      fc.property(
        fc.record({
          seed: fc.integer({ min: 0, max: 1_000_000 }),
          m: fc.integer({ min: 0, max: 400 }),
          n: fc.integer({ min: 0, max: 400 }),
          shift: fc.integer({ min: 0, max: 100 }),
        }),
        ({ seed, m, n, shift }) => {
          const next = mulberry32(seed);
          const q = randomRows(next, 1, 64);
          const k = randomRows(next, 1, 64);
          const at = (row: number[][], p: number) => rowOf(applyRope(matrixFromRows(row), [p]), 0);
          const original = dot(at(q, m), at(k, n));
          const shifted = dot(at(q, m + shift), at(k, n + shift));
          expect(Math.abs(original - shifted)).toBeLessThanOrEqual(1e-10);
        },
      ),
      { seed: 31, numRuns: 300 },
    );
  });

  it("applies independent positions per row", () => {
    const next = mulberry32(8);
    const rows = randomRows(next, 3, 8);
    const together = applyRope(matrixFromRows(rows), [5, 70, 300]);
    [5, 70, 300].forEach((position, r) => {
      const alone = applyRope(matrixFromRows([rows[r] as number[]]), [position]);
      expect(maxAbsDiffRows(alone, [rowOf(together, r)])).toBeLessThanOrEqual(1e-15);
    });
  });
});

describe("3D helix coordinates (Gate 1A addendum A)", () => {
  it("is (cos m*theta, sin m*theta, m)", () => {
    const point = ropeHelixPoint(100, 7, 128);
    const theta = ropeFrequency(7, 128);
    expect(point.x).toBeCloseTo(Math.cos(100 * theta), 14);
    expect(point.y).toBeCloseTo(Math.sin(100 * theta), 14);
    expect(point.z).toBe(100);
  });

  it("matches the NumPy helix fixtures", () => {
    expect(fixture.ropeHelix.length).toBeGreaterThanOrEqual(10);
    expect(fixture.ropeHelix.some((c) => c.m === 0)).toBe(true);
    expect(fixture.ropeHelix.some((c) => c.m === 512)).toBe(true);
    for (const c of fixture.ropeHelix) {
      const point = ropeHelixPoint(c.m, c.pairIndex, c.headDim, c.base);
      expect(Math.abs(point.x - c.x)).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(point.y - c.y)).toBeLessThanOrEqual(1e-10);
      expect(point.z).toBe(c.z);
    }
  });

  it("drops z to the same (x, y) the 2D RoPE view shows (<= 1e-10)", () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 512 }),
        fc.integer({ min: 0, max: 63 }),
        (m, pairIndex) => {
          const unit = new Array<number>(128).fill(0);
          unit[2 * pairIndex] = 1;
          const rotated = applyRope(matrixFromRows([unit]), [m]);
          const point = ropeHelixPoint(m, pairIndex, 128);
          expect(Math.abs(point.x - (rotated.data[2 * pairIndex] as number))).toBeLessThanOrEqual(1e-10);
          expect(Math.abs(point.y - (rotated.data[2 * pairIndex + 1] as number))).toBeLessThanOrEqual(1e-10);
        },
      ),
      { seed: 4, numRuns: 300 },
    );
  });

  it("keeps points on the unit cylinder (norm preserved within 1e-12)", () => {
    for (const [m, i] of [[0, 0], [512, 63], [257, 12], [3, 40]] as const) {
      const point = ropeHelixPoint(m, i, 128);
      expect(Math.abs(Math.hypot(point.x, point.y) - 1)).toBeLessThanOrEqual(1e-12);
    }
  });
});

describe("RoPE distance decay curve", () => {
  it("equals the mean cosine over frequency pairs", () => {
    const curve = ropeDecayCurve(64, 200);
    expect(curve).toHaveLength(201);
    expect(curve[0]).toBeCloseTo(1, 14);
    for (const delta of [1, 17, 100, 200]) {
      let total = 0;
      for (let i = 0; i < 32; i += 1) {
        total += Math.cos(delta * ropeFrequency(i, 64));
      }
      expect(Math.abs((curve[delta] as number) - total / 32)).toBeLessThanOrEqual(1e-12);
    }
  });

  it("equals dot(rope(ones, delta), rope(ones, 0)) / d", () => {
    const d = 32;
    const ones = matrixFromRows([new Array<number>(d).fill(1)]);
    const curve = ropeDecayCurve(d, 50);
    for (const delta of [0, 1, 9, 50]) {
      const a = rowOf(applyRope(ones, [delta]), 0);
      const b = rowOf(applyRope(ones, [0]), 0);
      expect(Math.abs((curve[delta] as number) - dot(a, b) / d)).toBeLessThanOrEqual(1e-12);
    }
  });
});
