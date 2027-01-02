import {
  attentionWeightParams,
  kvCachePerTokenBytes,
  type AttentionCostConfig,
} from "./cost-models";
import { positive } from "./matrix";

export type WeightPrecision = "fp16" | "int8" | "q8_0" | "q4_0";
export type KvPrecision = "fp16" | "int8";
export type AttentionPreset = Pick<
  AttentionCostConfig,
  "layers" | "dModel" | "numHeads" | "headDim"
> &
  (
    | { variant: "mha" | "mqa" }
    | { variant: "gqa"; numKvHeads: number }
    | { variant: "mla"; latentDim: number; ropeDim: number }
  );
export interface VramInput {
  parameterCount: number;
  contextTokens: number;
  batchSize: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  attention: AttentionPreset;
}
export interface VramEstimate {
  weightBytes: number;
  kvBytesPerToken: number;
  kvBytes: number;
  overheadBytes: number;
  totalBytes: number;
  gpuFits: {
    capacityGiB: number;
    capacityBytes: number;
    fits: boolean;
    remainingBytes: number;
  }[];
}
const GiB = 2 ** 30;

function weights(n: number, precision: WeightPrecision) {
  switch (precision) {
    case "fp16":
      return n * 2;
    case "int8":
      return n;
    case "q8_0":
    case "q4_0": {
      // Average GGUF block density, without per-tensor padding.
      const block = precision === "q8_0" ? 34 : 18;
      return Math.floor(n / 32) * block + Math.ceil(((n % 32) * block) / 32);
    }
    default:
      throw new RangeError("未対応の重み精度です");
  }
}

export function estimateVram({
  parameterCount,
  contextTokens,
  batchSize,
  weightPrecision,
  kvPrecision,
  attention,
}: VramInput): VramEstimate {
  positive(parameterCount, contextTokens, batchSize);
  if (kvPrecision !== "fp16" && kvPrecision !== "int8")
    throw new RangeError("未対応の KV 精度です");
  const cfg = {
    ...attention,
    bytesPerElement: kvPrecision === "fp16" ? 2 : 1,
  };
  const kvBytesPerToken = kvCachePerTokenBytes(cfg);
  const kvBytesPerBatchToken = kvBytesPerToken * batchSize;
  const kvBytes = kvBytesPerBatchToken * contextTokens;
  // All factors are positive integers, so total params bound every layer's products.
  positive(
    attention.numHeads * attention.headDim,
    attentionWeightParams(cfg),
    kvBytesPerToken,
    kvBytesPerBatchToken,
    kvBytes,
  );
  const weightBytes = weights(parameterCount, weightPrecision);
  const subtotal = weightBytes + kvBytes;
  positive(weightBytes, subtotal);
  const overheadBytes = GiB / 2 + Math.ceil(subtotal / 10);
  const totalBytes = subtotal + overheadBytes;
  positive(totalBytes);
  return {
    weightBytes,
    kvBytesPerToken,
    kvBytes,
    overheadBytes,
    totalBytes,
    gpuFits: [8, 16, 24, 32, 48, 80].map((capacityGiB) => {
      const capacityBytes = capacityGiB * GiB;
      return {
        capacityGiB,
        capacityBytes,
        fits: totalBytes <= capacityBytes,
        remainingBytes: capacityBytes - totalBytes,
      };
    }),
  };
}

export function inferParameterCount(...namesOrIds: string[]): number | null {
  let result: number | null = null;
  for (const value of namesOrIds) {
    const id = /^(?:~?[a-z0-9_.-]+\/)?([^\s/]+)$/i.exec(value)?.[1];
    const name = id?.replace(/:[^\s:]+.*$/, "") ?? value;
    if (/\d+\s*[x×]\s*\d+(?:\.\d+)?b\b/i.test(name)) return null;
    for (const match of name.matchAll(
      /(?:^|[^a-z0-9.])(\d+)(?:\.(\d+))?b(?![a-z0-9])/gi,
    )) {
      // Shift the decimal point exactly, including fractional billions.
      const fraction = (match[2] ?? "").replace(/0+$/, "");
      if (fraction.length > 9) return null;
      const n = Number(match[1] + fraction.padEnd(9, "0"));
      if (
        !Number.isSafeInteger(n) ||
        n <= 0 ||
        (result !== null && result !== n)
      )
        return null;
      result = n;
    }
  }
  return result;
}
