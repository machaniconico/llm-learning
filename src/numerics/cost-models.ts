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

function checkBudget(...values: number[]) {
  if (values.some((x) => x <= 0 || !Number.isFinite(x)))
    throw new RangeError("正の有限値を指定してください");
}
export function trainingFlops(params: number, tokens: number) {
  checkBudget(params, tokens);
  return 6 * params * tokens;
}
export function gpuHours(
  flops: number,
  peakFlopsPerGpu: number,
  utilization: number,
) {
  checkBudget(flops, peakFlopsPerGpu, utilization);
  return flops / (peakFlopsPerGpu * utilization) / 3600;
}
export interface TrainingBudgetConfig {
  params: number;
  tokens: number;
  peakFlopsPerGpu: number;
  utilization: number;
  gpuCount: number;
  pricePerGpuHour: number;
  bytesPerParam: number;
}
export function trainingBudget(c: TrainingBudgetConfig) {
  checkBudget(c.gpuCount, c.pricePerGpuHour, c.bytesPerParam);
  const flops = trainingFlops(c.params, c.tokens),
    hours = gpuHours(flops, c.peakFlopsPerGpu, c.utilization);
  return {
    flops,
    gpuHours: hours,
    wallClockHours: hours / c.gpuCount,
    costUsd: hours * c.pricePerGpuHour,
    weightBytes: c.params * c.bytesPerParam,
  };
}
export function fitPowerLaw(x: readonly number[], y: readonly number[]) {
  if (x.length < 2 || x.length !== y.length || x.every((v) => v === x[0]))
    throw new RangeError("異なる横軸の点が2つ以上必要です");
  function center(values: readonly number[]) {
    const logs = values.map((v) => {
      checkBudget(v);
      return Math.log(v);
    });
    const mean = logs.reduce((a, b) => a + b, 0) / logs.length;
    return { mean, delta: logs.map((v) => v - mean) };
  }
  const a = center(x),
    b = center(y);
  const covariance = a.delta.reduce((s, v, i) => s + v * b.delta[i]!, 0);
  const variance = a.delta.reduce((s, v) => s + v * v, 0);
  if (!variance) throw new RangeError("横軸の分散が0です");
  const exponent = covariance / variance;
  return { exponent, intercept: b.mean - exponent * a.mean };
}
