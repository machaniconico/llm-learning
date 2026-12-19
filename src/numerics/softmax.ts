import { zeros, type Matrix } from "./matrix";
export function softmax(values: ArrayLike<number>) {
  const out = Float64Array.from(values),
    max = out.reduce((m, v) => Math.max(m, v), -Infinity);
  if (!Number.isFinite(max)) throw new RangeError("最大値が有限ではありません");
  let sum = 0;
  for (let i = 0; i < out.length; i++) sum += out[i] = Math.exp(out[i]! - max);
  return out.map((v) => v / sum);
}
export function softmaxRows(m: Matrix) {
  const out = zeros(m.rows, m.cols);
  for (let i = 0; i < m.data.length; i += m.cols)
    out.data.set(softmax(m.data.subarray(i, i + m.cols)), i);
  return out;
}
