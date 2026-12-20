import { fitPowerLaw, trainingBudget } from "./cost-models";

export function estimate(
  c: Record<
    | "params"
    | "tokens"
    | "peak-tflops"
    | "utilization"
    | "gpus"
    | "price"
    | "bytes",
    number
  >,
) {
  const result = trainingBudget({
    params: c.params,
    tokens: c.tokens,
    peakFlopsPerGpu: c["peak-tflops"] * 1e12,
    utilization: c.utilization / 100,
    gpuCount: c.gpus,
    pricePerGpuHour: c.price,
    bytesPerParam: c.bytes,
  });
  if (!Object.values(result).every((v) => Number.isFinite(v) && v > 0))
    throw new RangeError("計算範囲を超えました。");
  return result;
}
export function fittedLoss(
  { intercept, exponent }: ReturnType<typeof fitPowerLaw>,
  params: number,
) {
  return Math.exp(intercept) * params ** exponent;
}
export function fitRuns(points: { params: number; heldOutLoss: number }[]) {
  const xs = points.map((p) => p.params);
  const { exponent, intercept } = fitPowerLaw(
    xs,
    points.map((p) => p.heldOutLoss),
  );
  return {
    exponent,
    intercept,
    ends: [Math.min(...xs), Math.max(...xs)].map((x) => ({
      x,
      y: fittedLoss({ intercept, exponent }, x),
    })),
  };
}
