import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";

export const ROOT = fileURLToPath(new URL("../../", import.meta.url));

export const NEW_SLUGS = [
  "m1-autograd",
  "m2-bpe",
  "m4-transformer-gpt",
  "m5-training-bugzoo",
  "m6-sampling-kvcache",
  "m7-scaling-estimation",
  "m8-eval-statistics",
] as const;
export type NewSlug = (typeof NEW_SLUGS)[number];

export function repoPath(...parts: string[]): string {
  return join(ROOT, ...parts);
}

export function at<T>(items: readonly T[], index: number): T {
  const value = items[index];
  if (value === undefined) {
    throw new RangeError(`index ${index} is out of range (${items.length})`);
  }
  return value;
}

// ---- deterministic PRNG owned by the tests (independent of src) ----------

export function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randInt(rng: () => number, lo: number, hi: number): number {
  return lo + Math.floor(rng() * (hi - lo + 1));
}

export function randRange(rng: () => number, lo: number, hi: number): number {
  return lo + rng() * (hi - lo);
}

export function pick<T>(rng: () => number, items: readonly T[]): T {
  return at(items, Math.floor(rng() * items.length));
}

// ---- numeric comparison helpers -------------------------------------------

export type Nested = number | readonly Nested[];

export function flatten(value: Nested): number[] {
  if (typeof value === "number") return [value];
  const out: number[] = [];
  for (const item of value) out.push(...flatten(item));
  return out;
}

/** Largest |a-b| / max(1, |b|); Infinity when the lengths differ. */
export function maxRelDiff(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
): number {
  if (actual.length !== expected.length) return Number.POSITIVE_INFINITY;
  let worst = 0;
  for (let i = 0; i < actual.length; i += 1) {
    const a = actual[i] ?? Number.NaN;
    const b = expected[i] ?? Number.NaN;
    const d = Math.abs(a - b) / Math.max(1, Math.abs(b));
    if (!(d <= worst)) worst = Number.isNaN(d) ? Number.POSITIVE_INFINITY : d;
  }
  return worst;
}

export function maxAbsDiff(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
): number {
  if (actual.length !== expected.length) return Number.POSITIVE_INFINITY;
  let worst = 0;
  for (let i = 0; i < actual.length; i += 1) {
    const d = Math.abs((actual[i] ?? Number.NaN) - (expected[i] ?? Number.NaN));
    if (!(d <= worst)) worst = Number.isNaN(d) ? Number.POSITIVE_INFINITY : d;
  }
  return worst;
}

// ---- schemas ------------------------------------------------------------------

const posInt = z.number().int().positive();
const vec = z.array(z.number());
const matrix = z.array(vec);

const header = {
  schemaVersion: z.literal(1),
  generator: z.literal("scripts/generate-reference.py"),
  numpyVersion: z.string().regex(/^\d+\.\d+/),
  seed: z.number().int(),
};

export const gptConfigSchema = z.object({
  vocabSize: posInt,
  contextLength: posInt,
  dModel: posInt,
  numLayers: posInt,
  numHeads: posInt,
  dFF: posInt.optional(),
  tieWeights: z.boolean(),
  bias: z.boolean(),
});
export type GptConfigJson = z.infer<typeof gptConfigSchema>;

export const trainConfigSchema = z
  .object({
    vocabSize: posInt,
    contextLength: posInt,
    dModel: posInt,
    numLayers: posInt,
    numHeads: posInt,
    dFF: posInt,
    tieWeights: z.boolean(),
    bias: z.boolean(),
    seed: z.number().int(),
    steps: posInt,
    batchSize: posInt,
    lr: z.number().positive(),
  })
  .passthrough();
export type TrainConfig = z.infer<typeof trainConfigSchema>;

export const trainRecordSchema = z.object({
  id: z.string().min(1),
  config: trainConfigSchema,
  steps: posInt,
  paramCount: posInt,
  losses: z.array(z.number()).min(1),
  divergedAtStep: z.number().int().nullable(),
  heldOutLoss: z.number(),
  reportedMetric: z.number().optional(),
});
export type TrainRecord = z.infer<typeof trainRecordSchema>;

const graphOpSchema = z.discriminatedUnion("op", [
  z.object({ op: z.literal("input"), index: z.number().int().nonnegative() }),
  z.object({ op: z.literal("const"), value: z.number() }),
  z.object({ op: z.literal("add"), a: z.number().int(), b: z.number().int() }),
  z.object({ op: z.literal("mul"), a: z.number().int(), b: z.number().int() }),
  z.object({
    op: z.literal("pow"),
    a: z.number().int(),
    exponent: z.number(),
  }),
  z.object({ op: z.literal("tanh"), a: z.number().int() }),
  z.object({ op: z.literal("relu"), a: z.number().int() }),
  z.object({ op: z.literal("exp"), a: z.number().int() }),
]);
export type GraphOpJson = z.infer<typeof graphOpSchema>;

const graphCase = z.object({
  id: z.string().min(1),
  nodes: z.array(graphOpSchema).min(1),
  output: z.number().int().nonnegative(),
  inputs: vec,
  values: vec,
  grads: vec,
});

export const m1Schema = z.object({
  ...header,
  randomGraphs: z.array(graphCase).min(20),
  visual: z.object({
    nodes: z.array(graphOpSchema).min(3),
    output: z.number().int().nonnegative(),
    inputs: vec,
  }),
  graph: z
    .array(
      z.object({ id: z.string().min(1), value: z.number(), grad: z.number() }),
    )
    .min(3),
});

export const m2Schema = z.object({
  ...header,
  corpus: z.string().min(1),
  merges: z.array(z.tuple([z.number().int(), z.number().int()])),
  encodeCases: z.array(
    z.object({
      id: z.string().min(1),
      text: z.string(),
      ids: z.array(z.number().int()),
    }),
  ),
  curve: z
    .array(
      z.object({
        merges: z.number().int().nonnegative(),
        tokenCount: posInt,
        bytesPerToken: z.number().positive(),
      }),
    )
    .min(5),
});

const gptParams = z.object({
  wte: matrix,
  wpe: matrix,
  blocks: z.array(
    z.object({
      ln1_g: vec,
      ln1_b: vec,
      w_qkv: matrix,
      b_qkv: vec,
      w_proj: matrix,
      b_proj: vec,
      ln2_g: vec,
      ln2_b: vec,
      w_fc: matrix,
      b_fc: vec,
      w_proj2: matrix,
      b_proj2: vec,
    }),
  ),
  lnf_g: vec,
  lnf_b: vec,
});

const breakdown = z.object({
  wte: z.number().int(),
  wpe: z.number().int(),
  blockEach: z.number().int(),
  blocks: z.number().int(),
  lnF: z.number().int(),
  lmHead: z.number().int(),
  total: z.number().int(),
});
export type BreakdownJson = z.infer<typeof breakdown>;

const tinyModel = z.object({
  config: gptConfigSchema,
  params: gptParams,
  tokens: z.array(z.array(z.number().int().nonnegative())).min(1),
  logits: z.array(z.array(z.array(z.number()))),
});

export const m4Schema = z.object({
  ...header,
  paramCases: z
    .array(z.object({ config: gptConfigSchema, expected: breakdown }))
    .min(5),
  tinyGpt: tinyModel,
  initLoss: z.object({
    config: gptConfigSchema,
    batches: z.literal(20),
    losses: z.array(z.number()).length(20),
    mean: z.number(),
  }),
  ablations: z.array(trainRecordSchema).length(4),
});

const adamwCase = z.object({
  id: z.string().min(1),
  hyper: z.object({
    lr: z.number().positive(),
    beta1: z.number(),
    beta2: z.number(),
    eps: z.number().positive(),
    weightDecay: z.number().nonnegative(),
  }),
  params0: vec,
  grads: matrix,
  trajectory: matrix,
});

export const m5Schema = z.object({
  ...header,
  adamw: z.array(adamwCase).min(2),
  schedule: z
    .array(
      z.object({
        id: z.string().min(1),
        peakLr: z.number().positive(),
        warmupSteps: posInt,
        totalSteps: posInt,
        minLr: z.number().nonnegative(),
        points: z.array(z.object({ step: z.number().int(), lr: z.number() })),
      }),
    )
    .min(2),
  clip: z
    .array(
      z.object({
        id: z.string().min(1),
        grads: matrix,
        maxNorm: z.number().positive(),
        norm: z.number(),
        clipped: matrix,
      }),
    )
    .min(3),
  bugZoo: z.object({
    baseline: trainRecordSchema,
    cases: z.array(
      z.object({
        id: z.string().min(1),
        bug: z.string().min(1),
        defectKeys: z.array(z.string()),
        record: trainRecordSchema,
      }),
    ),
  }),
});

export const m6Schema = z.object({
  ...header,
  sampling: z
    .array(
      z.object({
        id: z.string().min(1),
        logits: vec,
        temperature: z.number().nonnegative(),
        topK: z.number().int().nonnegative(),
        topP: z.number().positive(),
        probs: vec,
      }),
    )
    .min(12),
  kvTrace: tinyModel,
  counters: z
    .array(
      z.object({
        seqLen: posInt,
        withoutCache: posInt,
        withCache: posInt,
      }),
    )
    .min(4),
});

export const m7Schema = z.object({
  ...header,
  calculator: z
    .array(
      z.object({
        id: z.string().min(1),
        config: z.object({
          params: z.number().positive(),
          tokens: z.number().positive(),
          peakFlopsPerGpu: z.number().positive(),
          utilization: z.number().positive(),
          gpuCount: z.number().positive(),
          pricePerGpuHour: z.number().positive(),
          bytesPerParam: z.number().positive(),
        }),
        flops: z.number(),
        gpuHours: z.number(),
        wallClockHours: z.number(),
        costUsd: z.number(),
        weightBytes: z.number(),
      }),
    )
    .length(10),
  scaling: z.object({
    fit: z.object({
      xColumn: z.string().min(1),
      yColumn: z.string().min(1),
      exponent: z.number(),
      intercept: z.number(),
    }),
    points: z
      .array(
        z
          .object({
            id: z.string().min(1),
            params: posInt,
            tokens: z.number().positive(),
            heldOutLoss: z.number().positive(),
            record: trainRecordSchema,
          })
          .passthrough(),
      )
      .min(4),
  }),
});

export const m8Schema = z.object({
  ...header,
  se: z.object({ p: z.number(), n: posInt, value: z.number() }),
  normalQuantile: z.array(z.object({ p: z.number(), z: z.number() })).min(6),
  paired: z.object({
    n: posInt,
    a: z.array(z.number().int().min(0).max(1)),
    b: z.array(z.number().int().min(0).max(1)),
    accuracyA: z.number(),
    accuracyB: z.number(),
    unpaired: z.object({ z: z.number(), pValue: z.number() }),
    paired: z.object({
      statistic: z.number(),
      pValue: z.number(),
      n01: z.number().int(),
      n10: z.number().int(),
    }),
  }),
  power: z
    .array(
      z.object({
        p: z.number(),
        delta: z.number(),
        alpha: z.number(),
        power: z.number(),
        perGroup: posInt,
      }),
    )
    .min(4),
  bootstrap: z.object({
    trueP: z.number(),
    n: posInt,
    simulations: z.literal(2000),
    resamples: posInt,
    confidence: z.literal(0.95),
    seed: z.number().int(),
    coverage: z.number(),
  }),
});

export const SCHEMAS = {
  "m1-autograd": m1Schema,
  "m2-bpe": m2Schema,
  "m4-transformer-gpt": m4Schema,
  "m5-training-bugzoo": m5Schema,
  "m6-sampling-kvcache": m6Schema,
  "m7-scaling-estimation": m7Schema,
  "m8-eval-statistics": m8Schema,
} as const;

export function readFixtureBytes(
  dir: "tests" | "public",
  slug: string,
): Buffer {
  return readFileSync(repoPath(dir, "fixtures", `${slug}.json`));
}

export function loadFixture<S extends z.ZodTypeAny>(
  slug: string,
  schema: S,
): z.infer<S> {
  const text = readFixtureBytes("tests", slug).toString("utf8");
  return schema.parse(JSON.parse(text) as unknown) as z.infer<S>;
}
