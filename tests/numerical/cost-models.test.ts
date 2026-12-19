import { describe, expect, it } from "vitest";
import {
  attentionScoreMatrixBytes,
  attentionWeightParams,
  formatBytesIEC,
  kvCacheBytes,
  kvCachePerTokenBytes,
  type AttentionCostConfig,
} from "../../src/numerics/cost-models";
import { loadM3Fixture } from "../helpers/fixtures";

const GIB = 1024 ** 3;

const base = {
  layers: 32,
  dModel: 4096,
  numHeads: 32,
  headDim: 128,
  bytesPerElement: 2,
};

const MHA: AttentionCostConfig = { ...base, variant: "mha" };
const MQA: AttentionCostConfig = { ...base, variant: "mqa" };
const GQA: AttentionCostConfig = { ...base, variant: "gqa", numKvHeads: 8 };
const MLA: AttentionCostConfig = {
  ...base,
  variant: "mla",
  latentDim: 512,
  ropeDim: 64,
};

describe("AC-M3-05 attention score matrix estimate", () => {
  it("B=1, h=32, n=8192, fp16 is exactly 4 GiB", () => {
    const bytes = attentionScoreMatrixBytes({
      batch: 1,
      heads: 32,
      seqLen: 8192,
      bytesPerElement: 2,
    });
    expect(bytes).toBe(32 * 8192 ** 2 * 2);
    expect(bytes).toBe(4_294_967_296);
    expect(bytes).toBe(4 * GIB);
  });

  it("agrees with the NumPy fixture", () => {
    const { estimate } = loadM3Fixture();
    expect(estimate.bytes).toBe(4_294_967_296);
    expect(
      attentionScoreMatrixBytes({
        batch: estimate.batch,
        heads: estimate.heads,
        seqLen: estimate.seqLen,
        bytesPerElement: estimate.bytesPerElement,
      }),
    ).toBe(estimate.bytes);
  });

  it("scales linearly in batch and heads and quadratically in length", () => {
    const at = (batch: number, heads: number, seqLen: number) =>
      attentionScoreMatrixBytes({ batch, heads, seqLen, bytesPerElement: 2 });
    expect(at(2, 32, 8192)).toBe(2 * at(1, 32, 8192));
    expect(at(1, 64, 8192)).toBe(2 * at(1, 32, 8192));
    expect(at(1, 32, 16384)).toBe(4 * at(1, 32, 8192));
  });

  it.each([
    { batch: 0, heads: 32, seqLen: 8192, bytesPerElement: 2 },
    { batch: 1, heads: -1, seqLen: 8192, bytesPerElement: 2 },
    { batch: 1, heads: 32, seqLen: 1.5, bytesPerElement: 2 },
    { batch: 1, heads: 32, seqLen: 8192, bytesPerElement: 0 },
    { batch: 1, heads: 32, seqLen: Number.NaN, bytesPerElement: 2 },
  ])("rejects %j", (config) => {
    expect(() => attentionScoreMatrixBytes(config)).toThrow(RangeError);
  });
});

describe("KV cache sizing for each attention variant", () => {
  it("MHA: L=32, h=32, d_head=128, fp16, 4096 tokens is 2 GiB per sequence", () => {
    expect(kvCachePerTokenBytes(MHA)).toBe(2 * 32 * 32 * 128 * 2);
    expect(kvCachePerTokenBytes(MHA)).toBe(524_288);
    expect(kvCacheBytes(MHA, { batch: 1, seqLen: 4096 })).toBe(2 * GIB);
  });

  it("per-token bytes for MQA, GQA(8) and MLA(512+64)", () => {
    expect(kvCachePerTokenBytes(MQA)).toBe(16_384);
    expect(kvCachePerTokenBytes(GQA)).toBe(131_072);
    expect(kvCachePerTokenBytes(MLA)).toBe(36_864);
  });

  it("totals at n=8192 for the lab defaults", () => {
    const at = (c: AttentionCostConfig) => kvCacheBytes(c, { batch: 1, seqLen: 8192 });
    expect(at(MHA)).toBe(4_294_967_296);
    expect(at(MQA)).toBe(134_217_728);
    expect(at(GQA)).toBe(1_073_741_824);
    expect(at(MLA)).toBe(301_989_888);
  });

  it("orders the variants from largest to smallest cache", () => {
    const sizes = [MHA, GQA, MQA].map((c) => kvCachePerTokenBytes(c));
    expect(sizes).toEqual([...sizes].sort((a, b) => b - a));
    expect(kvCachePerTokenBytes(MLA)).toBeLessThan(kvCachePerTokenBytes(GQA));
  });

  it("multiplies by batch and sequence length", () => {
    expect(kvCacheBytes(MHA, { batch: 3, seqLen: 10 })).toBe(3 * 10 * 524_288);
  });

  it("makes GQA with kv = h equal MHA and kv = 1 equal MQA", () => {
    const full = { ...GQA, numKvHeads: 32 };
    const single = { ...GQA, numKvHeads: 1 };
    expect(kvCachePerTokenBytes(full)).toBe(kvCachePerTokenBytes(MHA));
    expect(kvCachePerTokenBytes(single)).toBe(kvCachePerTokenBytes(MQA));
  });

  it.each([
    ["gqa without kv heads", { ...base, variant: "gqa" as const }],
    ["gqa with indivisible kv heads", { ...GQA, numKvHeads: 5 }],
    ["mla without latent dim", { ...base, variant: "mla" as const, ropeDim: 64 }],
    ["mla without rope dim", { ...base, variant: "mla" as const, latentDim: 512 }],
    ["non-positive layers", { ...MHA, layers: 0 }],
    ["fractional heads", { ...MHA, numHeads: 2.5 }],
  ])("rejects %s", (_label, config) => {
    expect(() => kvCachePerTokenBytes(config as AttentionCostConfig)).toThrow(RangeError);
  });
});

describe("attention weight parameter counts (all layers)", () => {
  it("MHA is 4 * d * h * d_head per layer", () => {
    expect(attentionWeightParams(MHA)).toBe(32 * 4 * 4096 * 4096);
    expect(attentionWeightParams(MHA)).toBe(2_147_483_648);
  });

  it("MQA and GQA shrink only the K and V projections", () => {
    expect(attentionWeightParams(MQA)).toBe(1_107_296_256);
    expect(attentionWeightParams(GQA)).toBe(1_342_177_280);
    expect(attentionWeightParams(MQA)).toBeLessThan(attentionWeightParams(GQA));
    expect(attentionWeightParams(GQA)).toBeLessThan(attentionWeightParams(MHA));
  });

  it("MLA adds a latent down-projection, two up-projections and a rope key", () => {
    expect(attentionWeightParams(MLA)).toBe(1_283_457_024);
  });

  it("gives the lab's weight bar values in bytes (fp16)", () => {
    const bytes = (c: AttentionCostConfig) => attentionWeightParams(c) * c.bytesPerElement;
    expect(bytes(MHA)).toBe(4_294_967_296);
    expect(bytes(MQA)).toBe(2_214_592_512);
    expect(bytes(GQA)).toBe(2_684_354_560);
    expect(bytes(MLA)).toBe(2_566_914_048);
  });
});

describe("IEC byte formatting", () => {
  it.each([
    [0, "0 B"],
    [1, "1 B"],
    [1023, "1023 B"],
    [1024, "1.00 KiB"],
    [1536, "1.50 KiB"],
    [1_048_576, "1.00 MiB"],
    [134_217_728, "128.00 MiB"],
    [4_294_967_296, "4.00 GiB"],
    [1_073_741_824, "1.00 GiB"],
    [2 ** 40, "1.00 TiB"],
  ])("formats %i as %s", (bytes, expected) => {
    expect(formatBytesIEC(bytes)).toBe(expected);
  });

  it("honours the digits argument", () => {
    expect(formatBytesIEC(4_294_967_296, 0)).toBe("4 GiB");
    expect(formatBytesIEC(1536, 1)).toBe("1.5 KiB");
    expect(formatBytesIEC(301_989_888, 3)).toBe("288.000 MiB");
  });
});
