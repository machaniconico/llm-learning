import { z } from "zod";
import { checkSimulationWork } from "./resource-budget";

const count = z.number().int().positive().safe(),
  probability = z.number().min(0).max(1);
export const bootstrapSettings = z.object({
  trueP: probability,
  n: count.max(500),
  simulations: z.literal(2000),
  resamples: count.max(500),
  confidence: z.literal(0.95),
  seed: z.number().int().safe(),
});
export const sampleSettings = z.object({
  logits: z.array(z.number().finite()).min(1).max(128),
  temperature: z.number().finite().nonnegative(),
  k: z.number().int().nonnegative().safe(),
  p: probability.positive(),
});
export const requestSchema = z
  .object({
    requestId: count,
    delay: z.number().finite().nonnegative(),
    job: z.discriminatedUnion("type", [
      z.object({ type: z.literal("sample"), input: sampleSettings }),
      z.object({ type: z.literal("bootstrap"), input: bootstrapSettings }),
    ]),
  })
  .strict();
export type Job = z.infer<typeof requestSchema>["job"];
export function fitsBudget(job: Job) {
  // Resampling retains just one sample and one typed vector of means per iteration.
  const elements =
    job.type === "sample"
      ? job.input.logits.length * 8
      : job.input.n + job.input.resamples;
  return checkSimulationWork(32768 + elements * 64).ok;
}
export const responseSchema = z.discriminatedUnion("type", [
  z
    .object({
      type: z.literal("sample"),
      requestId: count,
      values: z.array(probability).min(1).max(128),
    })
    .strict(),
  z
    .object({
      type: z.literal("bootstrap"),
      requestId: count,
      coverage: probability,
    })
    .strict(),
]);
export type Result = z.infer<typeof responseSchema>;
