import { at } from "./b-num-fixtures";

type Mat = readonly (readonly number[])[];

export interface RefBlock {
  ln1_g: readonly number[];
  ln1_b: readonly number[];
  w_qkv: Mat;
  b_qkv: readonly number[];
  w_proj: Mat;
  b_proj: readonly number[];
  ln2_g: readonly number[];
  ln2_b: readonly number[];
  w_fc: Mat;
  b_fc: readonly number[];
  w_proj2: Mat;
  b_proj2: readonly number[];
}

export interface RefParams {
  wte: Mat;
  wpe: Mat;
  blocks: readonly RefBlock[];
  lnf_g: readonly number[];
  lnf_b: readonly number[];
}

function linear(
  x: readonly number[],
  w: Mat,
  b: readonly number[],
): number[] {
  const out = b.map((v) => v);
  for (let i = 0; i < x.length; i += 1) {
    const xi = at(x, i);
    const row = at(w, i);
    for (let j = 0; j < out.length; j += 1) {
      out[j] = at(out, j) + xi * at(row, j);
    }
  }
  return out;
}

function layerNorm(
  x: readonly number[],
  g: readonly number[],
  b: readonly number[],
): number[] {
  const n = x.length;
  const mean = x.reduce((s, v) => s + v, 0) / n;
  const variance = x.reduce((s, v) => s + (v - mean) * (v - mean), 0) / n;
  const inv = 1 / Math.sqrt(variance + 1e-5);
  return x.map((v, i) => (v - mean) * inv * at(g, i) + at(b, i));
}

function gelu(v: number): number {
  return (
    0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3)))
  );
}

/**
 * Float64 pre-LN GPT-2 forward for one sequence. Returns logits [T][V] for
 * every position. Independent of src/numerics and of the exercise code.
 */
export function referenceForward(
  numHeads: number,
  params: RefParams,
  tokens: readonly number[],
): number[][] {
  const d = at(params.wte, 0).length;
  const dh = d / numHeads;
  let x: number[][] = tokens.map((tok, t) =>
    at(params.wte, tok).map((v, i) => v + at(at(params.wpe, t), i)),
  );
  for (const block of params.blocks) {
    const qkv = x.map((row) =>
      linear(layerNorm(row, block.ln1_g, block.ln1_b), block.w_qkv, block.b_qkv),
    );
    const context: number[][] = x.map(() => new Array<number>(d).fill(0));
    for (let h = 0; h < numHeads; h += 1) {
      const lo = h * dh;
      for (let i = 0; i < x.length; i += 1) {
        const scores: number[] = [];
        for (let j = 0; j <= i; j += 1) {
          let s = 0;
          for (let c = 0; c < dh; c += 1) {
            s += at(at(qkv, i), lo + c) * at(at(qkv, j), d + lo + c);
          }
          scores.push(s / Math.sqrt(dh));
        }
        const top = Math.max(...scores);
        const exps = scores.map((s) => Math.exp(s - top));
        const total = exps.reduce((a, b) => a + b, 0);
        for (let j = 0; j <= i; j += 1) {
          const w = at(exps, j) / total;
          for (let c = 0; c < dh; c += 1) {
            const target = at(context, i);
            target[lo + c] =
              at(target, lo + c) + w * at(at(qkv, j), 2 * d + lo + c);
          }
        }
      }
    }
    x = x.map((row, i) => {
      const attn = linear(at(context, i), block.w_proj, block.b_proj);
      const mid = row.map((v, c) => v + at(attn, c));
      const hidden = linear(
        layerNorm(mid, block.ln2_g, block.ln2_b),
        block.w_fc,
        block.b_fc,
      ).map(gelu);
      const mlp = linear(hidden, block.w_proj2, block.b_proj2);
      return mid.map((v, c) => v + at(mlp, c));
    });
  }
  return x.map((row) => {
    const normed = layerNorm(row, params.lnf_g, params.lnf_b);
    return params.wte.map((emb) =>
      emb.reduce((s, v, i) => s + v * at(normed, i), 0),
    );
  });
}
