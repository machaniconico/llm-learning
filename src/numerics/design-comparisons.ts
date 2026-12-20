import { trainingBudget, trainingFlops, kvCacheBytes } from "./cost-models";
import { lessonValue } from "./lesson-math";

export const referenceRun = {
  params: 1e9,
  tokens: 20e9,
  peakFlopsPerGpu: 100e12,
  utilization: 0.4,
  gpuCount: 8,
  pricePerGpuHour: 2,
  bytesPerParam: 2,
};
const factors = [
  ["params", "N"],
  ["tokens", "D"],
  ["utilization", "MFU"],
  ["gpuCount", "GPU 台数"],
  ["pricePerGpuHour", "GPU 単価"],
] as const;
export type Metric = "gpuHours" | "wallClockHours" | "costUsd";
export function sensitivity(metric: Metric) {
  const baseline = trainingBudget(referenceRun)[metric];
  const rows = factors.map(([key, label]) => {
    const ratio = (factor: number) =>
      trainingBudget({ ...referenceRun, [key]: referenceRun[key] * factor })[
        metric
      ] / baseline;
    const half = ratio(0.5),
      double = ratio(2);
    return { key, label, half, double };
  });
  return {
    baseline,
    rows: rows.sort(
      (a, b) => (b.double - b.half) ** 2 - (a.double - a.half) ** 2,
    ),
  };
}

export function designPoints(module: 2 | 3 | 6 | 7) {
  if (module === 2)
    return [0, 1, 2, 3, 4, 5].map((merges) => {
      const input = { text: "banana banana banana", merges };
      const v = lessonValue("vocabulary", input);
      return {
        label: "V=" + v,
        x: lessonValue("embedding", { v, d: 64 }),
        y: lessonValue("compression", input),
      };
    });
  if (module === 7)
    return [0.25, 0.5, 1, 2, 4].map((x) => {
      const y =
        trainingFlops(referenceRun.params, referenceRun.tokens) /
        trainingFlops(x * 1e9, 1e9);
      return { label: x + "B", x, y };
    });
  return [1, 2, 4, 8].map((heads) => ({
    label: heads === 1 ? "MQA" : heads === 8 ? "MHA" : "GQA " + heads,
    x:
      kvCacheBytes(
        {
          variant: heads === 1 ? "mqa" : heads === 8 ? "mha" : "gqa",
          layers: 16,
          dModel: 512,
          numHeads: 8,
          headDim: 64,
          numKvHeads: heads,
          bytesPerElement: 2,
        },
        { batch: 1, seqLen: 2048 },
      ) /
      2 ** 20,
    y: heads,
  }));
}
