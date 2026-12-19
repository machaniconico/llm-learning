import type { LearningDatabase } from "./database";
import {
  validateCapstoneReport,
  type CapstoneFieldError,
  type CapstoneReport,
} from "../domain/assessment/capstone-schema";
export type CapstoneSubmitResult =
  | { ok: true; id: number; report: CapstoneReport }
  | { ok: false; errors: CapstoneFieldError[] };
export async function submitCapstone(
  db: LearningDatabase,
  input: unknown,
  nowMs: number,
): Promise<CapstoneSubmitResult> {
  const validation = validateCapstoneReport(input);
  if (!validation.ok) return validation;
  const id = await db
    .table<{ submittedAtMs: number; report: CapstoneReport }, number>(
      "capstoneSubmissions",
    )
    .add({ submittedAtMs: nowMs, report: validation.report });
  return { ...validation, id };
}
