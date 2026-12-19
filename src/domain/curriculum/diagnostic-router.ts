import { z } from "zod";
export const DIAGNOSTIC_MODULE_ORDER = [
  "M1-AUTOGRAD",
  "M2-BPE",
  "M3-ATTN",
  "M4-GPT",
  "M5-TRAIN",
  "M6-SAMPLE",
  "M7-SCALE",
  "M8-EVAL",
] as const;
export type DiagnosticModuleId = (typeof DIAGNOSTIC_MODULE_ORDER)[number];
export interface DiagnosticItemRef {
  id: string;
  moduleId: string;
}
export interface DiagnosticModuleResult {
  moduleId: DiagnosticModuleId;
  total: number;
  correct: number;
  required: number;
  cleared: boolean;
}
export interface DiagnosticRoute {
  startModuleId: DiagnosticModuleId | "capstone";
  perModule: DiagnosticModuleResult[];
}
export const DIAGNOSTIC_ITEM_COUNTS = {
  "M1-AUTOGRAD": 4,
  "M2-BPE": 3,
  "M3-ATTN": 4,
  "M4-GPT": 4,
  "M5-TRAIN": 4,
  "M6-SAMPLE": 4,
  "M7-SCALE": 4,
  "M8-EVAL": 3,
} as const;
export const DIAGNOSTIC_REQUIRED_CORRECT = {
  "M1-AUTOGRAD": 3,
  "M2-BPE": 2,
  "M3-ATTN": 3,
  "M4-GPT": 3,
  "M5-TRAIN": 3,
  "M6-SAMPLE": 3,
  "M7-SCALE": 3,
  "M8-EVAL": 2,
} as const;
const answer = z.object({
  itemId: z.string(),
  correct: z.boolean(),
  confidence: z.enum(["sure", "unsure"]).optional(),
});
export function routeDiagnostic(
  items: readonly DiagnosticItemRef[],
  answers: unknown,
): DiagnosticRoute {
  const known = new Map<string, string>(),
    results = new Map<string, boolean>();
  for (const x of Array.isArray(items) ? items : [])
    if (
      typeof x?.id === "string" &&
      DIAGNOSTIC_MODULE_ORDER.includes(x.moduleId) &&
      !known.has(x.id)
    )
      known.set(x.id, x.moduleId);
  for (const x of Array.isArray(answers) ? answers : []) {
    const result = answer.safeParse(x);
    if (result.success && !results.has(result.data.itemId))
      results.set(result.data.itemId, result.data.correct);
  }
  const perModule = DIAGNOSTIC_MODULE_ORDER.map((moduleId) => {
    const group = [...known].filter(([, id]) => moduleId === id);
    const required = DIAGNOSTIC_REQUIRED_CORRECT[moduleId],
      correct = group.filter(([id]) => results.get(id)).length;
    return {
      moduleId,
      total: group.length,
      correct,
      required,
      cleared: correct >= required,
    };
  });
  return {
    perModule,
    startModuleId: perModule.find((r) => !r.cleared)?.moduleId ?? "capstone",
  };
}
