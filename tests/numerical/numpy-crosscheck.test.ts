import { describe, expect, it } from "vitest";
import {
  groupedQueryAttention,
  multiHeadAttention,
  scaledDotProductAttention,
} from "../../src/numerics/attention";
import { matrixFromRows } from "../../src/numerics/matrix";
import { applyRope } from "../../src/numerics/rope";
import { rootPath } from "../helpers/paths";
import { runPythonJson } from "../helpers/python";
import { maxAbsDiffRows } from "../helpers/numeric";
import { mulberry32, randomRows } from "../helpers/rng";

type Rows = number[][];

interface SdpaInput {
  q: Rows;
  k: Rows;
  v: Rows;
  mask: boolean[][] | null;
}

interface MhaInput {
  x: Rows;
  wQ: Rows;
  wK: Rows;
  wV: Rows;
  wO: Rows;
  heads: number;
  causal: boolean;
}

interface GqaInput {
  x: Rows;
  wQ: Rows;
  wK: Rows;
  wV: Rows;
  wO: Rows;
  heads: number;
  kv: number;
  causal: boolean;
}

interface RopeInput {
  x: Rows;
  positions: number[];
  base: number;
}

interface Payload {
  sdpa: SdpaInput[];
  mha: MhaInput[];
  gqa: GqaInput[];
  rope: RopeInput[];
}

interface Expected {
  sdpa: { output: Rows; weights: Rows }[];
  mha: Rows[];
  gqa: Rows[];
  rope: Rows[];
}

const SCRIPT = `
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[2])
from reference_impl import scaled_dot_product_attention as sdpa, multi_head_attention as mha

p = json.load(open(sys.argv[1]))
out = {"sdpa": [], "mha": [], "gqa": [], "rope": []}

for c in p["sdpa"]:
    mask = None if c["mask"] is None else np.array(c["mask"], dtype=bool)
    o, w = sdpa(np.array(c["q"]), np.array(c["k"]), np.array(c["v"]), mask)
    out["sdpa"].append({"output": o.tolist(), "weights": w.tolist()})

for c in p["mha"]:
    o = mha(np.array(c["x"]), np.array(c["wQ"]), np.array(c["wK"]), np.array(c["wV"]), np.array(c["wO"]), c["heads"], c["causal"])
    out["mha"].append(o.tolist())

for c in p["gqa"]:
    x = np.array(c["x"]); h = c["heads"]; kv = c["kv"]
    dh = x.shape[1] // h
    q = x @ np.array(c["wQ"]); k = x @ np.array(c["wK"]); v = x @ np.array(c["wV"])
    n = x.shape[0]
    mask = np.tril(np.ones((n, n), dtype=bool)) if c["causal"] else None
    parts = []
    for i in range(h):
        g = i // (h // kv)
        o, _ = sdpa(q[:, i*dh:(i+1)*dh], k[:, g*dh:(g+1)*dh], v[:, g*dh:(g+1)*dh], mask)
        parts.append(o)
    out["gqa"].append((np.concatenate(parts, axis=-1) @ np.array(c["wO"])).tolist())

for c in p["rope"]:
    x = np.array(c["x"]); d = x.shape[1]
    half = d // 2
    theta = c["base"] ** (-2.0 * np.arange(half) / d)
    r = np.empty_like(x)
    for row, m in enumerate(c["positions"]):
        a = m * theta
        x0 = x[row, 0::2]; x1 = x[row, 1::2]
        r[row, 0::2] = x0 * np.cos(a) - x1 * np.sin(a)
        r[row, 1::2] = x0 * np.sin(a) + x1 * np.cos(a)
    out["rope"].append(r.tolist())

print(json.dumps(out))
`;

function buildPayload(seed: number): Payload {
  const next = mulberry32(seed);
  const rows = (r: number, c: number, s = 1) => randomRows(next, r, c, s);
  const sdpa: SdpaInput[] = [
    { q: rows(1, 1), k: rows(1, 1), v: rows(1, 1), mask: null },
    { q: rows(5, 3), k: rows(7, 3), v: rows(7, 4), mask: null },
    { q: rows(6, 8, 4), k: rows(6, 8, 4), v: rows(6, 2), mask: null },
    {
      q: rows(4, 5),
      k: rows(4, 5),
      v: rows(4, 5),
      mask: Array.from({ length: 4 }, (_, i) =>
        Array.from({ length: 4 }, (_, j) => j <= i),
      ),
    },
    {
      q: rows(5, 4),
      k: rows(6, 4),
      v: rows(6, 3),
      mask: Array.from({ length: 5 }, (_, i) =>
        Array.from({ length: 6 }, (_, j) => (i + j) % 3 !== 0 || j === 0),
      ),
    },
    { q: rows(3, 16, 30), k: rows(3, 16, 30), v: rows(3, 4), mask: null },
  ];
  const dense = (
    n: number,
    d: number,
    heads: number,
    causal: boolean,
  ): MhaInput => ({
    x: rows(n, d),
    wQ: rows(d, d, 1 / Math.sqrt(d)),
    wK: rows(d, d, 1 / Math.sqrt(d)),
    wV: rows(d, d, 1 / Math.sqrt(d)),
    wO: rows(d, d, 1 / Math.sqrt(d)),
    heads,
    causal,
  });
  const mha = [
    dense(1, 4, 1, false),
    dense(6, 8, 2, true),
    dense(9, 16, 4, false),
    dense(7, 32, 8, true),
    dense(5, 12, 3, true),
  ];
  const grouped = (
    n: number,
    d: number,
    heads: number,
    kv: number,
    causal: boolean,
  ): GqaInput => {
    const dh = d / heads;
    return {
      x: rows(n, d),
      wQ: rows(d, d, 0.4),
      wK: rows(d, kv * dh, 0.4),
      wV: rows(d, kv * dh, 0.4),
      wO: rows(d, d, 0.4),
      heads,
      kv,
      causal,
    };
  };
  const gqa = [
    grouped(6, 16, 8, 1, true),
    grouped(6, 16, 8, 2, false),
    grouped(5, 16, 8, 8, true),
    grouped(8, 24, 6, 3, true),
  ];
  const rope: RopeInput[] = [
    { x: rows(3, 2), positions: [0, 1, 512], base: 10_000 },
    { x: rows(4, 8), positions: [3, 9, 100, 256], base: 10_000 },
    { x: rows(2, 128), positions: [511, 512], base: 10_000 },
    { x: rows(3, 16), positions: [7, 8, 9], base: 500 },
  ];
  return { sdpa, mha, gqa, rope };
}

describe("AC-M3-01 live cross-check against an independent NumPy implementation", () => {
  it("agrees on random inputs for attention, MHA, GQA and RoPE (<= 1e-10)", async () => {
    for (const seed of [101, 202]) {
      const payload = buildPayload(seed);
      const expected = await runPythonJson<Expected>(SCRIPT, payload, [
        rootPath("tests", "numerical", "python"),
      ]);

      payload.sdpa.forEach((c, i) => {
        const out = scaledDotProductAttention(
          matrixFromRows(c.q),
          matrixFromRows(c.k),
          matrixFromRows(c.v),
          { mask: c.mask },
        );
        const want = expected.sdpa[i];
        expect(maxAbsDiffRows(out.output, want?.output ?? []), `sdpa ${i} output`).toBeLessThanOrEqual(1e-10);
        expect(maxAbsDiffRows(out.weights, want?.weights ?? []), `sdpa ${i} weights`).toBeLessThanOrEqual(1e-10);
      });

      payload.mha.forEach((c, i) => {
        const out = multiHeadAttention(
          matrixFromRows(c.x),
          {
            numHeads: c.heads,
            wQ: matrixFromRows(c.wQ),
            wK: matrixFromRows(c.wK),
            wV: matrixFromRows(c.wV),
            wO: matrixFromRows(c.wO),
          },
          { causal: c.causal },
        );
        expect(maxAbsDiffRows(out.output, expected.mha[i] ?? []), `mha ${i}`).toBeLessThanOrEqual(1e-10);
      });

      payload.gqa.forEach((c, i) => {
        const out = groupedQueryAttention(
          matrixFromRows(c.x),
          {
            numHeads: c.heads,
            numKvHeads: c.kv,
            wQ: matrixFromRows(c.wQ),
            wK: matrixFromRows(c.wK),
            wV: matrixFromRows(c.wV),
            wO: matrixFromRows(c.wO),
          },
          { causal: c.causal },
        );
        expect(maxAbsDiffRows(out.output, expected.gqa[i] ?? []), `gqa ${i}`).toBeLessThanOrEqual(1e-10);
      });

      payload.rope.forEach((c, i) => {
        const out = applyRope(matrixFromRows(c.x), c.positions, c.base);
        expect(maxAbsDiffRows(out, expected.rope[i] ?? []), `rope ${i}`).toBeLessThanOrEqual(1e-10);
      });
    }
  }, 240_000);
});
