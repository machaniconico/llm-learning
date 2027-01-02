import { expect, it } from "vitest";
import {
  estimateVram,
  inferParameterCount,
  type VramInput,
  type AttentionPreset,
} from "../../src/numerics/vram";

const shape = { layers: 32, dModel: 4096, numHeads: 32, headDim: 128 };
const base: VramInput = {
  parameterCount: 8e9,
  weightPrecision: "q4_0",
  kvPrecision: "fp16",
  contextTokens: 4096,
  batchSize: 1,
  attention: { ...shape, variant: "gqa", numKvHeads: 8 },
};
const estimate = (patch: Partial<VramInput> = {}) =>
  estimateVram({ ...base, ...patch });

it("N1 rounds the final byte, including partial blocks", () => {
  for (const [weightPrecision, bytes] of [
    ["fp16", 16e9],
    ["int8", 8e9],
    ["q8_0", 8.5e9],
    ["q4_0", 4.5e9],
  ] as const)
    expect(estimate({ weightPrecision }).weightBytes).toBe(bytes);
  expect(
    estimate({ parameterCount: 33, weightPrecision: "q8_0" }).weightBytes,
  ).toBe(36);
  expect(estimate({ parameterCount: 33 }).weightBytes).toBe(19);
});

it("N2 scales KV independently of weights", () => {
  const cases: [AttentionPreset, number][] = [
    [{ ...shape, variant: "mha" }, 524288],
    [base.attention, 131072],
    [{ ...shape, variant: "mqa" }, 16384],
    [{ ...shape, variant: "mla", latentDim: 512, ropeDim: 64 }, 36864],
    [{ ...shape, variant: "gqa", numKvHeads: 1 }, 16384],
    [{ ...shape, variant: "gqa", numKvHeads: 32 }, 524288],
  ];
  for (const [attention, bytes] of cases) {
    expect(estimate({ attention }).kvBytesPerToken).toBe(bytes);
    expect(estimate({ attention, kvPrecision: "int8" }).kvBytesPerToken).toBe(
      bytes / 2,
    );
    for (const patch of [{ batchSize: 2 }, { contextTokens: 8192 }])
      expect(estimate({ attention, ...patch })).toMatchObject({
        weightBytes: 4.5e9,
        kvBytes: bytes * 8192,
      });
  }
});

it("N3 uses unrounded bytes for inclusive GPU limits", () => {
  const result = estimate();
  expect(result).toMatchObject({
    kvBytes: 536870912,
    overheadBytes: 1040558004,
    totalBytes: 6077428916,
  });
  expect(result.gpuFits.map((g) => g.capacityGiB)).toEqual([
    8, 16, 24, 32, 48, 80,
  ]);
  expect(result.gpuFits.every((g) => g.fits)).toBe(true);
  for (const [delta, remainingBytes] of [
    [-1, 2],
    [0, 0],
    [1, -1],
  ] as const) {
    const test = estimate({
      attention: {
        variant: "mqa",
        layers: 1,
        numHeads: 1,
        headDim: 1,
        dModel: 2,
      },
      weightPrecision: "int8",
      kvPrecision: "int8",
      contextTokens: 1,
      parameterCount: 7320966979 + delta,
    });
    expect(test.totalBytes).toBe(2 ** 33 - remainingBytes);
    expect(test.gpuFits[0]).toMatchObject({
      capacityBytes: 2 ** 33,
      remainingBytes,
      fits: delta <= 0,
    });
  }
  expect(
    estimate({ parameterCount: 70e9, weightPrecision: "fp16" }).gpuFits.every(
      (g) => !g.fits,
    ),
  ).toBe(true);
});

it("N4 reads only unambiguous total parameter counts", () => {
  expect(inferParameterCount("35B A3B", "qwen/35b-a3b")).toBe(35e9);
  expect(inferParameterCount("70B/llama-3.1-8b-instruct:free")).toBe(8e9);
  expect(inferParameterCount("7B / 70B")).toBeNull();
  expect(inferParameterCount("Foo 8B / Instruct")).toBe(8_000_000_000);
  for (const n of [7, 70, 0.5])
    expect(inferParameterCount(n + "B")).toBe(n * 1e9);
  expect(inferParameterCount("7B", "70B")).toBeNull();
  for (const s of [
    "",
    "gpt-6.3-astra",
    "8x7B",
    "A3B",
    "7B 70B",
    "0B",
    "0.0000000001B",
    "9007200B",
    "7B/model:8b",
  ])
    expect(inferParameterCount(s)).toBeNull();
});

it("N4 rejects Attention dimensions and KV byte counts outside the safe integer range", () => {
  const max = Number.MAX_SAFE_INTEGER;
  const attention = {
    variant: "mqa",
    layers: 1,
    dModel: 1,
    numHeads: 1,
    headDim: 1,
  } as const;
  const input: VramInput = {
    parameterCount: 1,
    contextTokens: 1,
    batchSize: 1,
    weightPrecision: "int8",
    kvPrecision: "int8",
    attention,
  };

  // KV bytes stay safe while the per-layer or total parameter count overflows.
  const unsafeParams: AttentionPreset[] = [
    { ...attention, dModel: 2 ** 51 },
    { ...attention, dModel: 2 ** 50, layers: 2 },
    {
      ...attention,
      variant: "mla",
      dModel: 2 ** 27,
      latentDim: 2 ** 26,
      ropeDim: 1,
    },
  ];
  for (const preset of unsafeParams)
    expect(() => estimateVram({ ...input, attention: preset })).toThrow(
      RangeError,
    );

  expect(() =>
    estimateVram({
      ...input,
      attention: { ...attention, numHeads: max, headDim: 2 },
    }),
  ).toThrow(RangeError);
  expect(() =>
    estimateVram({
      ...input,
      attention: { ...attention, variant: "mla", latentDim: max, ropeDim: 1 },
    }),
  ).toThrow(RangeError);
  expect(() =>
    estimateVram({ ...input, attention: { ...attention, layers: max } }),
  ).toThrow(RangeError);
});

it("N4 rejects unsafe inputs, results and invalid shapes", () => {
  for (const n of [0, -1, 1.5, Infinity, NaN, 2 ** 53]) {
    for (const key of ["parameterCount", "batchSize", "contextTokens"])
      expect(() => estimate({ [key]: n })).toThrow(RangeError);
    expect(() =>
      estimate({ attention: { ...base.attention, layers: n } }),
    ).toThrow(RangeError);
  }
  for (const patch of [
    { weightPrecision: "bad" },
    { kvPrecision: "bad" },
    { contextTokens: Number.MAX_SAFE_INTEGER },
    { parameterCount: 9e15, weightPrecision: "int8" },
    ...[
      { variant: "bad" },
      { variant: "gqa" },
      { variant: "gqa", numKvHeads: 3 },
      { variant: "mla", ropeDim: 64 },
      { variant: "mla", latentDim: 512 },
    ].map((a) => ({ attention: { ...shape, ...a } })),
  ])
    expect(() => estimate(patch as Partial<VramInput>)).toThrow(RangeError);
});
