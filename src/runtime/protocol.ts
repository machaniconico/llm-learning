import { z } from "zod";
import { checkPythonCode, checkPythonOutput } from "./resource-budget";
const n = z.number().finite(),
  int = n.int(),
  count = int.nonnegative(),
  requestId = int.positive(),
  b = z.boolean(),
  s = z.string();
export const pythonRunRequestSchema = z
  .object({
    requestId,
    type: z.enum(["run", "grade"]),
    code: s.refine((v) => checkPythonCode(v).ok),
    hiddenTests: s.optional(),
  })
  .strict()
  .refine((r) => r.type === "run" || !!r.hiddenTests?.trim());
const grade = z
  .object({
    passed: count,
    total: count,
    results: z.object({ name: s, passed: b, message: s }).strict().array(),
  })
  .strict();
export const pythonResponseSchema = z.union([
  z.object({ type: z.literal("ready") }).strict(),
  z
    .object({
      type: z.literal("result"),
      requestId,
      mode: z.enum(["run", "grade"]),
      ok: b,
      stdout: s,
      stderr: s,
      durationMs: n.nonnegative(),
      grade: grade.optional(),
    })
    .strict()
    .refine((r) => checkPythonOutput(r.stdout, r.stderr).ok),
  z
    .object({
      type: z.literal("error"),
      requestId: requestId.nullable(),
      code: z.enum([
        "CODE_TOO_LARGE",
        "OUTPUT_TOO_LARGE",
        "TIMEOUT",
        "LOAD_FAILED",
        "INVALID_MESSAGE",
        "RUNTIME_ERROR",
        "STOPPED",
      ]),
      message: s,
    })
    .strict(),
]);
const m = n.min(0).max(512);
export const simulationRequestSchema = z.union([
  z
    .object({
      type: z.literal("surface"),
      requestId,
      x: n.min(-2).max(2),
      y: n.min(-2).max(2),
    })
    .strict(),
  z
    .object({
      type: z.literal("rope"),
      requestId,
      m,
      pairIndex: count,
      headDim: int.min(2).max(256).multipleOf(2),
      base: n.positive(),
    })
    .strict()
    .refine((r) => r.pairIndex < r.headDim / 2),
  z
    .object({
      type: z.literal("attention-map"),
      requestId,
      seqLen: requestId.max(4096),
      dK: requestId.max(256),
      numHeads: requestId.max(64),
      causal: b,
      seed: int,
    })
    .strict(),
]);
const xy = z.object({ x: n, y: n }).strict();
export const simulationResponseSchema = z.discriminatedUnion("type", [
  z
    .object({
      type: z.literal("surface-result"),
      requestId,
      x: n,
      y: n,
      z: n,
      gradX: n,
      gradY: n,
      workBytes: count,
    })
    .strict(),
  z
    .object({
      type: z.literal("rope-result"),
      requestId,
      m,
      pairIndex: count,
      theta: n,
      rope2d: xy,
      helix: xy.extend({ z: n }),
      workBytes: count,
    })
    .strict(),
  z
    .object({
      type: z.literal("attention-map-result"),
      requestId,
      weights: n.array().array().array(),
      workBytes: count,
    })
    .strict(),
  z
    .object({
      type: z.literal("error"),
      requestId: requestId.nullable(),
      code: z.enum(["RESOURCE_LIMIT", "INVALID_MESSAGE", "INTERNAL"]),
      message: s,
    })
    .strict(),
]);
export type SimulationRequest = z.infer<typeof simulationRequestSchema>;
export type SimulationResponse = z.infer<typeof simulationResponseSchema>;
export type PythonRequest = z.infer<typeof pythonRunRequestSchema>;
export type PythonResponse = z.infer<typeof pythonResponseSchema>;
export function createLatestGate() {
  let id = 0;
  return {
    next: () => ++id,
    isLatest: (value: number) => id > 0 && id === value,
  };
}
