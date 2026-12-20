import type { AttentionVariant } from "./cost-models";
export function attentionLabConfig(variant: AttentionVariant) {
  return {
    variant,
    batch: 1,
    seqLen: 8192,
    dModel: 4096,
    numHeads: 32,
    headDim: 128,
    layers: 32,
    numKvHeads: variant === "mqa" ? 1 : variant === "gqa" ? 8 : 32,
    latentDim: 512,
    ropeDim: 64,
    bytesPerElement: 2,
  };
}
