export interface AttentionOptions {
  mask?: readonly (readonly boolean[])[] | null;
  causal?: boolean;
} // mask[i][j] true = 参照可。causal は j <= i。両方指定は AND。causal で n_q !== n_k は RangeError
export interface MultiHeadParams {
  numHeads: number;
  wQ: Matrix;
  wK: Matrix;
  wV: Matrix;
  wO: Matrix;
} // 全て d_model x d_model
export interface GroupedParams {
  numHeads: number;
  numKvHeads: number;
  wQ: Matrix;
  wK: Matrix;
  wV: Matrix;
  wO: Matrix;
} // wQ: d x (h*dh), wK/wV: d x (kv*dh), wO: (h*dh) x d
export interface ShapeRow {
  name: "x" | "q" | "k" | "v" | "scores" | "weights" | "context" | "output";
  shape: number[];
}
import { matmul, zeros, transpose, positive, type Matrix } from "./matrix";
import { softmaxRows } from "./softmax";
export function scaledDotProductAttention(
  q: Matrix,
  k: Matrix,
  v: Matrix,
  options: AttentionOptions = {},
) {
  const { weights, output } = computeAttention(q, k, v, options, false);
  return { weights, output };
}

export function attentionTrace(
  q: Matrix,
  k: Matrix,
  v: Matrix,
  options: AttentionOptions = {},
) {
  return computeAttention(q, k, v, options, true);
}

function computeAttention(
  q: Matrix,
  k: Matrix,
  v: Matrix,
  { mask, causal }: AttentionOptions,
  trace: boolean,
) {
  if (
    (causal && q.rows !== k.rows) ||
    (mask && (mask.length !== q.rows || mask.some((r) => r.length !== k.rows)))
  )
    throw new RangeError("マスクの形状を確認してください");
  const raw = matmul(q, transpose(k));
  // Reuse the score buffer unless the caller needs intermediate matrices.
  const scaled = trace ? zeros(raw.rows, raw.cols) : raw;
  const masked = trace ? zeros(raw.rows, raw.cols) : raw;
  const divisor = Math.sqrt(q.cols);
  raw.data.forEach((x, index) => {
    const i = Math.floor(index / k.rows),
      j = index % k.rows;
    scaled.data[index] = x / divisor;
    if ((causal && j > i) || (mask && !mask[i]![j]))
      masked.data[index] = -Infinity;
    else if (trace) masked.data[index] = scaled.data[index]!;
  });
  const weights = softmaxRows(masked);
  return { raw, scaled, masked, weights, output: matmul(weights, v) };
}
export function groupedQueryAttention(
  x: Matrix,
  p: GroupedParams,
  o?: AttentionOptions,
) {
  const { numHeads: h, numKvHeads: g, wQ, wK, wV, wO } = p,
    d = wQ.cols / h;
  positive(h, g, h / g, d);
  if (wK.cols !== g * d || wV.cols !== g * d || wO.cols !== x.cols)
    throw new RangeError("射影形状が一致しません");
  const q = matmul(x, wQ),
    k = matmul(x, wK),
    v = matmul(x, wV),
    context = zeros(x.rows, wQ.cols),
    weights: Matrix[] = [];
  function head(a: Matrix, t: number) {
    const part = zeros(x.rows, d);
    for (let i = 0; i < x.rows; i++) {
      const offset = i * a.cols + t * d;
      part.data.set(a.data.subarray(offset, offset + d), i * d);
    }
    return part;
  }
  for (let t = 0; t < h; t++) {
    const kv = Math.floor((t * g) / h),
      result = scaledDotProductAttention(
        head(q, t),
        head(k, kv),
        head(v, kv),
        o,
      );
    weights.push(result.weights);
    for (let i = 0; i < x.rows; i++)
      context.data.set(
        result.output.data.subarray(i * d, (i + 1) * d),
        i * wQ.cols + t * d,
      );
  }
  return { weights, output: matmul(context, wO) };
}
export function multiHeadAttention(
  x: Matrix,
  p: MultiHeadParams,
  o?: AttentionOptions,
) {
  if (x.cols !== p.wQ.cols) throw new RangeError("モデル次元が一致しません");
  return groupedQueryAttention(x, { ...p, numKvHeads: p.numHeads }, o);
}
export function attentionShapeTrace({
  batch: b,
  seqLen: n,
  dModel: d,
  numHeads: h,
  numKvHeads: g,
}: {
  batch: number;
  seqLen: number;
  dModel: number;
  numHeads: number;
  numKvHeads: number;
}): ShapeRow[] {
  positive(b, n, d, h, g, h / g, d / h);
  const x = [b, n, d],
    q = [b, h, n, d / h],
    k = [b, g, n, d / h],
    scores = [b, h, n, n];
  return Object.entries({
    x,
    q,
    k,
    v: k,
    scores,
    weights: scores,
    context: q,
    output: x,
  }).map(([name, shape]) => ({ name: name as ShapeRow["name"], shape }));
}
