import { z } from "zod";
export const moduleManifestSchema = z.object({
  id: z.string(), // e.g. "M3-ATTN"
  slug: z.string(),
  revision: z.number().int().positive(),
  phase: z.number().int().min(0).max(6),
  title: z.string(),
  titleEn: z.string(),
  tracks: z
    .array(z.enum(["common", "research", "systems", "post-training"]))
    .min(1),
  prerequisites: z.array(z.string()),
  objectives: z
    .array(
      z.object({
        id: z.string(),
        description: z.string(),
        competency: z.enum(["C1", "C2", "C3", "C4", "C5", "C6"]),
      }),
    )
    .min(3),
  ladder: z.object({
    derive: z.object({ itemIds: z.array(z.string()).min(1) }),
    implement: z.object({ exerciseId: z.string() }),
    debug: z.object({
      caseIds: z.array(z.string()).min(1),
      predictionRequired: z.literal(true),
    }),
    estimate: z.object({
      drillIds: z.array(z.string()).min(1),
      toleranceLog10: z.number().default(0.18),
    }),
    defend: z.object({ promptIds: z.array(z.string()).min(1) }),
  }),
  labIds: z.array(z.string()).min(1),
  sources: z
    .array(
      z.object({
        ref: z.string(),
        pointer: z.string(), // e.g. "§3.2.1, Eq.1"
      }),
    )
    .min(2),
  timeBudgetMin: z.number().int().positive(),
  tier: z.enum(["A", "B", "C"]),
});
