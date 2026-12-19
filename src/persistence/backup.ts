export type ImportResult =
  | { ok: true; counts: Record<TableName, number> }
  | {
      ok: false;
      error:
        | "invalid_json"
        | "schema_mismatch"
        | "version_mismatch"
        | "write_failed";
      message: string;
    };
import { z } from "zod";
import { consistentProgress } from "../domain/progress/mastery-fsm";
import { TABLE_NAMES, type TableName, type LearningDatabase } from "./database";
export const CURRENT_SCHEMA_VERSION = 1;
const s = z.string(),
  b = z.boolean(),
  n = z.number().finite(),
  count = n.int().nonnegative(),
  score = n.min(0).max(1),
  stage = count.max(6),
  id = count.optional(),
  value = z.union([s, b, n]);
const tables = z
  .object({
    moduleProgress: z
      .object({
        moduleId: s,
        state: z.enum([
          "locked",
          "available",
          "in_progress",
          "passed",
          "retained",
          "mastered",
        ]),
        enteredAtMs: n.nullable(),
        ladder: z
          .object({
            deriveCompleted: b,
            implementPassRate: score,
            debugCorrectCount: count,
            debugTotalCount: count,
            estimatePassed: b,
            defendWritten: b,
            quizScore: score,
          })
          .strict(),
        updatedAtMs: n,
      })
      .strict()
      .array(),
    quizAttempts: z
      .object({
        id,
        moduleId: s,
        quizId: s,
        answers: z
          .object({
            itemId: s,
            correct: b,
            confidence: z.enum(["sure", "unsure"]),
          })
          .strict()
          .array(),
        score,
        attemptedAtMs: n,
      })
      .strict()
      .array(),
    exerciseAttempts: z
      .object({
        id,
        exerciseId: s,
        passedTests: count,
        totalTests: count,
        durationMs: n.nonnegative(),
        attemptedAtMs: n,
      })
      .strict()
      .array(),
    codeDrafts: z
      .object({ exerciseId: s, code: s, updatedAtMs: n })
      .strict()
      .array(),
    labProgress: z
      .object({
        labId: s,
        missionStep: count,
        completed: b,
        state: z.record(value),
        updatedAtMs: n,
      })
      .strict()
      .array(),
    predictionLogs: z
      .object({
        id,
        experimentId: s,
        predictionText: s,
        choice: s,
        predictedAt: n,
        revealedAt: n.nullable(),
      })
      .strict()
      .array(),
    reviewCards: z
      .object({
        id: s,
        moduleId: s,
        source: z.enum(["quiz", "seed"]),
        stage,
        lapses: count,
        dueAtMs: n,
        lastReviewedAtMs: n.nullable(),
      })
      .strict()
      .array(),
    reviewEvents: z
      .object({
        id,
        cardId: s,
        rating: z.enum(["again", "hard", "good", "easy"]),
        reviewedAtMs: n,
        stageBefore: stage,
        stageAfter: stage,
        dueAtMs: n,
        lapsesAfter: count,
      })
      .strict()
      .array(),
    capstoneSubmissions: z
      .object({ id, submittedAtMs: n, report: z.record(z.unknown()) })
      .strict()
      .array(),
    settings: z.object({ key: s, value }).strict().array(),
    meta: z.object({ key: s, value: value.nullable() }).strict().array(),
  })
  .strict();
const backup = z
  .object({ schemaVersion: z.literal(CURRENT_SCHEMA_VERSION), tables })
  .strict();
export function exportAllData(db: LearningDatabase) {
  return db.transaction("r", db.tables, async () => {
    const rows = await Promise.all(
      TABLE_NAMES.map(async (name) => [name, await db.table(name).toArray()]),
    );
    const doc = backup.parse({
      schemaVersion: CURRENT_SCHEMA_VERSION,
      tables: Object.fromEntries(rows),
    });
    doc.tables.moduleProgress =
      doc.tables.moduleProgress.map(consistentProgress);
    return JSON.stringify(doc);
  });
}
export async function importAllData(
  db: LearningDatabase,
  json: string,
): Promise<ImportResult> {
  let raw;
  try {
    raw = JSON.parse(json);
  } catch {
    return {
      ok: false,
      error: "invalid_json",
      message: "JSON を読み取れません",
    };
  }
  if (typeof raw?.schemaVersion === "number" && raw.schemaVersion !== 1)
    return {
      ok: false,
      error: "version_mismatch",
      message: "バージョンが異なります",
    };
  const parsed = backup.safeParse(raw);
  if (
    !parsed.success ||
    parsed.data.tables.moduleProgress.some(
      (row) => consistentProgress(row) !== row,
    )
  )
    return {
      ok: false,
      error: "schema_mismatch",
      message: "データ形式が異なります",
    };
  const counts = {} as Record<TableName, number>;
  try {
    await db.transaction("rw", db.tables, async () => {
      for (const name of TABLE_NAMES) await db.table(name).clear();
      for (const name of TABLE_NAMES) {
        const rows = parsed.data.tables[name];
        counts[name] = rows.length;
        await db.table(name).bulkAdd(rows);
      }
    });
    return { ok: true, counts };
  } catch {
    return {
      ok: false,
      error: "write_failed",
      message: "保存できなかったため元に戻しました",
    };
  }
}
