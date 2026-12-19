export type AttentionVariant = "mha" | "mqa" | "gqa" | "mla";
export interface AttentionCostConfig {
  variant: AttentionVariant;
  layers: number;
  dModel: number;
  numHeads: number;
  headDim: number;
  numKvHeads?: number; // gqa 必須。numHeads を割り切ること
  latentDim?: number;
  ropeDim?: number; // mla 必須
  bytesPerElement: number;
}
import { positive } from "./matrix";
export function attentionScoreMatrixBytes({
  batch,
  heads,
  seqLen,
  bytesPerElement,
}: {
  batch: number;
  heads: number;
  seqLen: number;
  bytesPerElement: number;
}) {
  positive(batch, heads, seqLen, bytesPerElement);
  return batch * heads * seqLen ** 2 * bytesPerElement;
}
function dimensions({
  variant,
  layers,
  dModel: d,
  numHeads: h,
  headDim: w,
  numKvHeads: g,
  latentDim: c = 0,
  ropeDim: r = 0,
  bytesPerElement,
}: AttentionCostConfig) {
  positive(layers, d, h, w, bytesPerElement);
  const width = h * w;
  if (variant === "mla") {
    positive(c, r);
    return {
      cached: c + r,
      params: 2 * d * width + d * c + 2 * c * width + d * r,
    };
  }
  if (!["mha", "mqa", "gqa"].includes(variant))
    throw new RangeError("注意機構の方式を確認してください");
  const kv = variant === "mha" ? h : variant === "mqa" ? 1 : (g ?? 0);
  positive(kv, h / kv);
  return { cached: 2 * kv * w, params: 2 * d * (width + kv * w) };
}
export const kvCachePerTokenBytes = (c: AttentionCostConfig) =>
  dimensions(c).cached * c.layers * c.bytesPerElement;
export const attentionWeightParams = (c: AttentionCostConfig) =>
  dimensions(c).params * c.layers;
export function kvCacheBytes(
  c: AttentionCostConfig,
  { batch, seqLen }: { batch: number; seqLen: number },
) {
  positive(batch, seqLen);
  return kvCachePerTokenBytes(c) * batch * seqLen;
}
export function formatBytesIEC(bytes: number, digits = 2) {
  if (!Number.isFinite(bytes) || bytes < 0)
    throw new RangeError("容量は有限の非負値で指定してください");
  if (bytes < 1024) return bytes.toFixed(0) + " B";
  const index = Math.min(4, Math.floor(Math.log2(bytes) / 10));
  return (
    (bytes / 1024 ** index).toFixed(digits) +
    " " +
    ["B", "KiB", "MiB", "GiB", "TiB"][index]
  );
}
