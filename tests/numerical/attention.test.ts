import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  attentionShapeTrace,
  groupedQueryAttention,
  multiHeadAttention,
  scaledDotProductAttention,
} from "../../src/numerics/attention";
import {
  matrixFromRows,
  matrixToRows,
  type Matrix,
} from "../../src/numerics/matrix";
import { loadM3Fixture, type MhaCase } from "../helpers/fixtures";
import {
  maxAbsDiffMatrices,
  maxAbsDiffRows,
  rowOf,
  rowSums,
} from "../helpers/numeric";
import { mulberry32, randomRows, shuffledIndices } from "../helpers/rng";

const fixture = loadM3Fixture();

function causalMask(n: number): boolean[][] {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => j <= i),
  );
}

function mhaParams(c: MhaCase) {
  return {
    numHeads: c.numHeads,
    wQ: matrixFromRows(c.wQ),
    wK: matrixFromRows(c.wK),
    wV: matrixFromRows(c.wV),
    wO: matrixFromRows(c.wO),
  };
}

function randomMha(seed: number, n: number, dModel: number, heads: number) {
  const next = mulberry32(seed);
  const scale = 1 / Math.sqrt(dModel);
  return {
    x: matrixFromRows(randomRows(next, n, dModel)),
    params: {
      numHeads: heads,
      wQ: matrixFromRows(randomRows(next, dModel, dModel, scale)),
      wK: matrixFromRows(randomRows(next, dModel, dModel, scale)),
      wV: matrixFromRows(randomRows(next, dModel, dModel, scale)),
      wO: matrixFromRows(randomRows(next, dModel, dModel, scale)),
    },
  };
}

function permuteRows(m: Matrix, order: number[]): Matrix {
  return matrixFromRows(order.map((r) => rowOf(m, r)));
}

describe("AC-M3-01 float64 agreement with NumPy fixtures (<= 1e-10)", () => {
  it("scaled dot product attention matches every fixture case", () => {
    expect(fixture.sdpa.length).toBeGreaterThanOrEqual(6);
    for (const c of fixture.sdpa) {
      const out = scaledDotProductAttention(
        matrixFromRows(c.q),
        matrixFromRows(c.k),
        matrixFromRows(c.v),
        { causal: c.causal && c.mask === null, mask: c.mask },
      );
      expect(maxAbsDiffRows(out.output, c.output), `${c.id} output`).toBeLessThanOrEqual(1e-10);
      expect(maxAbsDiffRows(out.weights, c.weights), `${c.id} weights`).toBeLessThanOrEqual(1e-10);
    }
  });

  it("multi-head attention matches every fixture case", () => {
    expect(fixture.mha.length).toBeGreaterThanOrEqual(4);
    for (const c of fixture.mha) {
      const out = multiHeadAttention(matrixFromRows(c.x), mhaParams(c), {
        causal: c.causal,
      });
      expect(maxAbsDiffRows(out.output, c.output), `${c.id} output`).toBeLessThanOrEqual(1e-10);
      expect(out.weights).toHaveLength(c.numHeads);
      out.weights.forEach((head, h) => {
        const expected = c.weights[h] ?? [];
        expect(maxAbsDiffRows(head, expected), `${c.id} head ${h}`).toBeLessThanOrEqual(1e-10);
      });
    }
  });

  it("grouped-query attention matches every fixture case", () => {
    expect(fixture.gqa.length).toBeGreaterThanOrEqual(3);
    for (const c of fixture.gqa) {
      const out = groupedQueryAttention(
        matrixFromRows(c.x),
        { ...mhaParams(c), numKvHeads: c.numKvHeads ?? 1 },
        { causal: c.causal },
      );
      expect(maxAbsDiffRows(out.output, c.output), `${c.id} output`).toBeLessThanOrEqual(1e-10);
      out.weights.forEach((head, h) => {
        expect(maxAbsDiffRows(head, c.weights[h] ?? []), `${c.id} head ${h}`).toBeLessThanOrEqual(1e-10);
      });
    }
  });

  it("agrees with a hand computed 2-key example", () => {
    const q = matrixFromRows([[1, 0]]);
    const k = matrixFromRows([
      [1, 0],
      [0, 1],
    ]);
    const v = matrixFromRows([
      [1, 2],
      [3, 4],
    ]);
    const { output, weights } = scaledDotProductAttention(q, k, v);
    const a = Math.exp(1 / Math.SQRT2);
    const w0 = a / (a + 1);
    expect(Math.abs((weights.data[0] as number) - w0)).toBeLessThanOrEqual(1e-14);
    expect(Math.abs((weights.data[1] as number) - (1 - w0))).toBeLessThanOrEqual(1e-14);
    expect(Math.abs((output.data[0] as number) - (w0 * 1 + (1 - w0) * 3))).toBeLessThanOrEqual(1e-14);
    expect(Math.abs((output.data[1] as number) - (w0 * 2 + (1 - w0) * 4))).toBeLessThanOrEqual(1e-14);
  });

  it("stays finite for very large logits (stable softmax)", () => {
    const q = matrixFromRows([[300, 300]]);
    const k = matrixFromRows([
      [300, 300],
      [-300, -300],
    ]);
    const v = matrixFromRows([[1], [0]]);
    const { output, weights } = scaledDotProductAttention(q, k, v);
    expect(Number.isFinite(output.data[0] as number)).toBe(true);
    expect(weights.data[0]).toBeCloseTo(1, 12);
    expect(weights.data[1]).toBeCloseTo(0, 12);
  });
});

describe("AC-M3-02 causality (<= 1e-12) and row sums (1 +/- 1e-6)", () => {
  it.each([2, 3, 5, 8, 17])("later positions never affect earlier outputs (n=%i)", (n) => {
    const next = mulberry32(100 + n);
    const q = matrixFromRows(randomRows(next, n, 6));
    const k = matrixFromRows(randomRows(next, n, 6));
    const v = matrixFromRows(randomRows(next, n, 4));
    const base = scaledDotProductAttention(q, k, v, { causal: true });
    for (let i = 0; i < n; i += 1) {
      const noisyK = matrixFromRows(
        matrixToRows(k).map((row, j) => (j > i ? row.map((x) => x + 25 * (next() - 0.5)) : row)),
      );
      const noisyV = matrixFromRows(
        matrixToRows(v).map((row, j) => (j > i ? row.map((x) => x + 25 * (next() - 0.5)) : row)),
      );
      const changed = scaledDotProductAttention(q, noisyK, noisyV, { causal: true });
      for (let r = 0; r <= i; r += 1) {
        const a = rowOf(base.output, r);
        const b = rowOf(changed.output, r);
        const worst = Math.max(...a.map((x, c) => Math.abs(x - (b[c] as number))));
        expect(worst, `row ${r} after perturbing > ${i}`).toBeLessThanOrEqual(1e-12);
      }
    }
  });

  it("the explicit lower-triangular mask behaves like causal", () => {
    const next = mulberry32(5);
    const q = matrixFromRows(randomRows(next, 7, 4));
    const k = matrixFromRows(randomRows(next, 7, 4));
    const v = matrixFromRows(randomRows(next, 7, 3));
    const a = scaledDotProductAttention(q, k, v, { causal: true });
    const b = scaledDotProductAttention(q, k, v, { mask: causalMask(7) });
    expect(maxAbsDiffMatrices(a.output, b.output)).toBeLessThanOrEqual(1e-12);
    expect(maxAbsDiffMatrices(a.weights, b.weights)).toBeLessThanOrEqual(1e-12);
  });

  it("the unmasked control is sensitive to future tokens", () => {
    const next = mulberry32(6);
    const q = matrixFromRows(randomRows(next, 5, 4));
    const k = matrixFromRows(randomRows(next, 5, 4));
    const v = matrixFromRows(randomRows(next, 5, 3));
    const base = scaledDotProductAttention(q, k, v);
    const noisy = matrixFromRows(
      matrixToRows(v).map((row, j) => (j === 4 ? row.map((x) => x + 5) : row)),
    );
    const changed = scaledDotProductAttention(q, k, noisy);
    const diff = Math.abs((base.output.data[0] as number) - (changed.output.data[0] as number));
    expect(diff).toBeGreaterThan(1e-6);
  });

  it("causal weights have a zero upper triangle in every head", () => {
    const { x, params } = randomMha(31, 6, 8, 4);
    const out = multiHeadAttention(x, params, { causal: true });
    for (const head of out.weights) {
      for (let i = 0; i < 6; i += 1) {
        for (let j = i + 1; j < 6; j += 1) {
          expect(Math.abs(head.data[i * 6 + j] as number)).toBeLessThanOrEqual(1e-12);
        }
      }
    }
  });

  it("property: row sums stay within 1 +/- 1e-6 for any shape, scale and mask", () => {
    fc.assert(
      fc.property(
        fc.record({
          seed: fc.integer({ min: 0, max: 1_000_000 }),
          nq: fc.integer({ min: 1, max: 10 }),
          nk: fc.integer({ min: 1, max: 10 }),
          dk: fc.integer({ min: 1, max: 12 }),
          scale: fc.constantFrom(0.01, 1, 10, 80),
          useMask: fc.boolean(),
        }),
        ({ seed, nq, nk, dk, scale, useMask }) => {
          const next = mulberry32(seed);
          const q = matrixFromRows(randomRows(next, nq, dk, scale));
          const k = matrixFromRows(randomRows(next, nk, dk, scale));
          const v = matrixFromRows(randomRows(next, nk, 3));
          const mask = useMask
            ? Array.from({ length: nq }, (_, i) =>
                Array.from({ length: nk }, (_, j) => j === i % nk || next() < 0.5),
              )
            : null;
          const { weights } = scaledDotProductAttention(q, k, v, { mask });
          for (const total of rowSums(weights)) {
            expect(Math.abs(total - 1)).toBeLessThanOrEqual(1e-6);
          }
          for (const w of weights.data) {
            expect(w).toBeGreaterThanOrEqual(0);
          }
        },
      ),
      { seed: 20261220, numRuns: 200 },
    );
  });

  it("property: causality holds for random multi-head inputs", () => {
    fc.assert(
      fc.property(
        fc.record({
          seed: fc.integer({ min: 0, max: 1_000_000 }),
          n: fc.integer({ min: 2, max: 9 }),
          heads: fc.constantFrom(1, 2, 4),
          cut: fc.integer({ min: 0, max: 7 }),
        }),
        ({ seed, n, heads, cut }) => {
          const i = cut % (n - 1);
          const { x, params } = randomMha(seed, n, 8, heads);
          const base = multiHeadAttention(x, params, { causal: true });
          const next = mulberry32(seed + 1);
          const noisyX = matrixFromRows(
            matrixToRows(x).map((row, j) => (j > i ? row.map(() => 10 * (next() - 0.5)) : row)),
          );
          const changed = multiHeadAttention(noisyX, params, { causal: true });
          for (let r = 0; r <= i; r += 1) {
            const a = rowOf(base.output, r);
            const b = rowOf(changed.output, r);
            const worst = Math.max(...a.map((value, c) => Math.abs(value - (b[c] as number))));
            expect(worst).toBeLessThanOrEqual(1e-12);
          }
        },
      ),
      { seed: 99, numRuns: 100 },
    );
  });
});

describe("AC-M3-03 permutation equivariance without positional information", () => {
  it("scaled dot product attention commutes with row permutations", () => {
    for (const seed of [1, 2, 3, 4]) {
      const next = mulberry32(seed);
      const n = 6 + seed;
      const q = matrixFromRows(randomRows(next, n, 5));
      const k = matrixFromRows(randomRows(next, n, 5));
      const v = matrixFromRows(randomRows(next, n, 3));
      const order = shuffledIndices(next, n);
      const base = scaledDotProductAttention(q, k, v);
      const permuted = scaledDotProductAttention(
        permuteRows(q, order),
        permuteRows(k, order),
        permuteRows(v, order),
      );
      expect(maxAbsDiffMatrices(permuted.output, permuteRows(base.output, order))).toBeLessThanOrEqual(1e-10);
    }
  });

  it("multi-head attention commutes with permutations of the input rows", () => {
    for (const [seed, heads] of [
      [10, 1],
      [11, 2],
      [12, 4],
      [13, 8],
    ] as const) {
      const { x, params } = randomMha(seed, 9, 16, heads);
      const next = mulberry32(seed * 3);
      const order = shuffledIndices(next, 9);
      const base = multiHeadAttention(x, params);
      const permuted = multiHeadAttention(permuteRows(x, order), params);
      expect(maxAbsDiffMatrices(permuted.output, permuteRows(base.output, order))).toBeLessThanOrEqual(1e-10);
    }
  });

  it("property: equivariance holds for random sizes", () => {
    fc.assert(
      fc.property(
        fc.record({
          seed: fc.integer({ min: 0, max: 1_000_000 }),
          n: fc.integer({ min: 1, max: 12 }),
          heads: fc.constantFrom(1, 2, 4),
        }),
        ({ seed, n, heads }) => {
          const { x, params } = randomMha(seed, n, 8, heads);
          const order = shuffledIndices(mulberry32(seed + 7), n);
          const base = multiHeadAttention(x, params);
          const permuted = multiHeadAttention(permuteRows(x, order), params);
          expect(maxAbsDiffMatrices(permuted.output, permuteRows(base.output, order))).toBeLessThanOrEqual(1e-10);
        },
      ),
      { seed: 17, numRuns: 100 },
    );
  });

  it("is deliberately not equivariant once a causal mask is added", () => {
    const { x, params } = randomMha(21, 6, 8, 2);
    const order = [5, 4, 3, 2, 1, 0];
    const base = multiHeadAttention(x, params, { causal: true });
    const permuted = multiHeadAttention(permuteRows(x, order), params, { causal: true });
    expect(maxAbsDiffMatrices(permuted.output, permuteRows(base.output, order))).toBeGreaterThan(1e-6);
  });
});

describe("Grouped-query attention structure", () => {
  function replicateKv(w: Matrix, kvHeads: number, heads: number, headDim: number): Matrix {
    const rows = matrixToRows(w);
    const perGroup = heads / kvHeads;
    return matrixFromRows(
      rows.map((row) => {
        const out: number[] = [];
        for (let h = 0; h < heads; h += 1) {
          const kv = Math.floor(h / perGroup);
          out.push(...row.slice(kv * headDim, (kv + 1) * headDim));
        }
        return out;
      }),
    );
  }

  it.each([
    [4, 4],
    [4, 2],
    [4, 1],
    [8, 2],
  ])("h=%i, kv=%i equals MHA with the KV projections replicated per group", (heads, kv) => {
    const dModel = 16;
    const headDim = dModel / heads;
    const next = mulberry32(heads * 10 + kv);
    const x = matrixFromRows(randomRows(next, 7, dModel));
    const wQ = matrixFromRows(randomRows(next, dModel, dModel, 0.3));
    const wO = matrixFromRows(randomRows(next, dModel, dModel, 0.3));
    const wK = matrixFromRows(randomRows(next, dModel, kv * headDim, 0.3));
    const wV = matrixFromRows(randomRows(next, dModel, kv * headDim, 0.3));
    const grouped = groupedQueryAttention(x, { numHeads: heads, numKvHeads: kv, wQ, wK, wV, wO }, { causal: true });
    const full = multiHeadAttention(
      x,
      {
        numHeads: heads,
        wQ,
        wK: replicateKv(wK, kv, heads, headDim),
        wV: replicateKv(wV, kv, heads, headDim),
        wO,
      },
      { causal: true },
    );
    expect(maxAbsDiffMatrices(grouped.output, full.output)).toBeLessThanOrEqual(1e-10);
  });

  it("rejects incompatible head counts", () => {
    const next = mulberry32(2);
    const x = matrixFromRows(randomRows(next, 3, 8));
    const w = matrixFromRows(randomRows(next, 8, 8));
    const narrow = matrixFromRows(randomRows(next, 8, 6));
    expect(() =>
      groupedQueryAttention(x, { numHeads: 4, numKvHeads: 3, wQ: w, wK: narrow, wV: narrow, wO: w }),
    ).toThrow(RangeError);
  });
});

describe("Shape and argument validation", () => {
  it("rejects dimension mismatches with RangeError", () => {
    const q = matrixFromRows([[1, 2, 3]]);
    const k = matrixFromRows([[1, 2]]);
    const v = matrixFromRows([[1]]);
    expect(() => scaledDotProductAttention(q, k, v)).toThrow(RangeError);
    const k2 = matrixFromRows([[1, 2, 3], [4, 5, 6]]);
    expect(() => scaledDotProductAttention(q, k2, v)).toThrow(RangeError);
  });

  it("rejects causal masks on non-square score matrices", () => {
    const q = matrixFromRows([[1, 2]]);
    const k = matrixFromRows([[1, 2], [3, 4]]);
    const v = matrixFromRows([[1], [2]]);
    expect(() => scaledDotProductAttention(q, k, v, { causal: true })).toThrow(RangeError);
  });

  it("rejects d_model that heads do not divide", () => {
    const { x, params } = randomMha(1, 3, 6, 3);
    expect(() => multiHeadAttention(x, { ...params, numHeads: 4 })).toThrow(RangeError);
  });
});

describe("Tensor shape trace for the shape inspector", () => {
  it("traces MHA, MQA and GQA shapes in canonical order", () => {
    const common = { batch: 1, seqLen: 8192, dModel: 4096, numHeads: 32 };
    const names = ["x", "q", "k", "v", "scores", "weights", "context", "output"];
    const shapes = (kv: number) =>
      Object.fromEntries(
        attentionShapeTrace({ ...common, numKvHeads: kv }).map((row) => [row.name, row.shape]),
      );
    expect(attentionShapeTrace({ ...common, numKvHeads: 32 }).map((r) => r.name)).toEqual(names);

    const mha = shapes(32);
    expect(mha.x).toEqual([1, 8192, 4096]);
    expect(mha.q).toEqual([1, 32, 8192, 128]);
    expect(mha.k).toEqual([1, 32, 8192, 128]);
    expect(mha.v).toEqual([1, 32, 8192, 128]);
    expect(mha.scores).toEqual([1, 32, 8192, 8192]);
    expect(mha.weights).toEqual([1, 32, 8192, 8192]);
    expect(mha.context).toEqual([1, 32, 8192, 128]);
    expect(mha.output).toEqual([1, 8192, 4096]);

    expect(shapes(1).k).toEqual([1, 1, 8192, 128]);
    expect(shapes(1).v).toEqual([1, 1, 8192, 128]);
    expect(shapes(8).k).toEqual([1, 8, 8192, 128]);
    expect(shapes(8).q).toEqual([1, 32, 8192, 128]);
  });

  it("follows the batch dimension", () => {
    const rows = attentionShapeTrace({ batch: 3, seqLen: 5, dModel: 8, numHeads: 2, numKvHeads: 2 });
    expect(rows.find((r) => r.name === "scores")?.shape).toEqual([3, 2, 5, 5]);
  });

  it.each([
    { batch: 1, seqLen: 4, dModel: 10, numHeads: 3, numKvHeads: 3 },
    { batch: 1, seqLen: 4, dModel: 8, numHeads: 4, numKvHeads: 3 },
    { batch: 0, seqLen: 4, dModel: 8, numHeads: 4, numKvHeads: 4 },
    { batch: 1, seqLen: 0, dModel: 8, numHeads: 4, numKvHeads: 4 },
  ])("rejects inconsistent configuration %j", (config) => {
    expect(() => attentionShapeTrace(config)).toThrow(RangeError);
  });
});
