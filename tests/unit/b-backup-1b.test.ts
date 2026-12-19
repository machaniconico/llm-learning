// AC-G-12 with decision D6 rows, and the X2 import guard for all eight modules.
// Contract: .omc/r3-1b/domain-contracts.md section 3.5. Uses only 1A persistence contracts.
import "fake-indexeddb/auto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { evaluateLadder, type LadderEvidence } from "../../src/domain/progress/mastery-fsm";
import { createCard, reviewCard } from "../../src/domain/srs/scheduler";
import { scoreQuiz, type QuizAnswer } from "../../src/domain/assessment/quiz-scorer";
import { exportAllData, importAllData } from "../../src/persistence/backup";
import { LearningDatabase } from "../../src/persistence/database";

const TABLES = [
  "moduleProgress",
  "quizAttempts",
  "exerciseAttempts",
  "codeDrafts",
  "labProgress",
  "predictionLogs",
  "reviewCards",
  "reviewEvents",
  "capstoneSubmissions",
  "settings",
  "meta",
] as const;

const EIGHT_MODULES = [
  "M1-AUTOGRAD",
  "M2-BPE",
  "M3-ATTN",
  "M4-GPT",
  "M5-TRAIN",
  "M6-SAMPLE",
  "M7-SCALE",
  "M8-EVAL",
] as const;

const opened: LearningDatabase[] = [];
let counter = 0;

function freshDb(): LearningDatabase {
  counter += 1;
  const db = new LearningDatabase(`b-backup-1b-${process.pid}-${counter}-${Math.random().toString(36).slice(2)}`);
  opened.push(db);
  return db;
}

afterEach(async () => {
  while (opened.length > 0) {
    const db = opened.pop();
    if (db !== undefined) {
      db.close();
      await db.delete();
    }
  }
});

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function fullLadder(overrides: Partial<LadderEvidence> = {}): LadderEvidence {
  return {
    deriveCompleted: true,
    implementPassRate: 1,
    debugCorrectCount: 6,
    debugTotalCount: 6,
    estimatePassed: true,
    defendWritten: true,
    quizScore: 0.9,
    ...overrides,
  };
}

function loadDiagnosticItemIds(): string[] {
  const path = fileURLToPath(new URL("../../src/content/quizzes/diagnostic-30q.json", import.meta.url));
  const raw: unknown = JSON.parse(readFileSync(path, "utf8"));
  if (!isRecord(raw) || !Array.isArray(raw["questions"])) throw new Error("diagnostic-30q.json needs a questions array");
  return (raw["questions"] as unknown[]).map((q) => {
    if (!isRecord(q) || typeof q["id"] !== "string") throw new Error("question id must be a string");
    return q["id"];
  });
}

async function populateD6(db: LearningDatabase, diagnosticIds: readonly string[]): Promise<void> {
  const answers: QuizAnswer[] = diagnosticIds.map((itemId, index) => ({
    itemId,
    correct: index % 3 !== 0,
    confidence: index % 2 === 0 ? "sure" : "unsure",
  }));
  const card = createCard("review-m5-1", 1_700_000_000_000);
  const reviewed = reviewCard(card, "good", 1_700_086_400_000);
  if (!reviewed.ok) throw new Error("review fixture failed");

  await db.table("moduleProgress").bulkPut(
    EIGHT_MODULES.map((moduleId, index) => ({
      moduleId,
      state: index % 2 === 0 ? "in_progress" : "passed",
      enteredAtMs: index % 2 === 0 ? null : 1_700_000_000_000 + index,
      ladder: fullLadder(index % 2 === 0 ? { quizScore: 0.5 } : {}),
      updatedAtMs: 1_700_000_000_000 + index * 1000,
    })),
  );
  await db.table("quizAttempts").add({
    moduleId: "DIAGNOSTIC",
    quizId: "diagnostic-30q",
    answers,
    score: scoreQuiz(answers).score,
    attemptedAtMs: 1_700_000_001_000,
  });
  await db.table("quizAttempts").add({
    moduleId: "M5-TRAIN",
    quizId: "m5-training-bugzoo",
    answers: answers.slice(0, 5),
    score: scoreQuiz(answers.slice(0, 5)).score,
    attemptedAtMs: 1_700_000_002_000,
  });
  await db.table("exerciseAttempts").add({
    exerciseId: "m2-bpe",
    passedTests: 8,
    totalTests: 8,
    durationMs: 1234,
    attemptedAtMs: 1_700_000_003_000,
  });
  await db.table("codeDrafts").put({ exerciseId: "m2-bpe", code: "def train_bpe(text, n):\n    return []\n", updatedAtMs: 1_700_000_003_500 });
  await db.table("labProgress").put({
    labId: "bugzoo",
    missionStep: 2,
    completed: false,
    state: { debugRawCorrect: 7, debugCaseCount: 8, debugAnswered: 8, debugRequired: 6, debugFollowUpCorrect: 3, note: "確認用" },
    updatedAtMs: 1_700_000_004_000,
  });
  await db.table("predictionLogs").add({
    experimentId: "m4-ablation-residual",
    predictionText: "残差を外すと悪化する",
    choice: "a-greater",
    predictedAt: 1_700_000_005_000,
    revealedAt: 1_700_000_005_900,
  });
  await db.table("reviewCards").put({ ...reviewed.card, moduleId: "M5-TRAIN", source: "quiz" });
  await db.table("reviewEvents").add(reviewed.event);
  await db.table("capstoneSubmissions").add({
    submittedAtMs: 1_700_000_006_000,
    report: {
      lossCurve: [
        { step: 0, loss: 5.5321 },
        { step: 100, loss: 2.4418123456789012 },
      ],
      ablation: {
        experimentId: "m4-ablation-layernorm",
        predictionText: "LN を外すと悪化する \u{1F600}",
        choice: "b-greater",
        predictedAt: 1_700_000_005_000,
        revealedAt: 1_700_000_005_100,
      },
      estimate: { value: 6.4, unit: "GiB" },
      measurement: { value: 1e-7, unit: "GiB" },
      assumption: "結合文字 e\u0301 と 日本語 を含む",
      precisionText: "2.4418123456789012",
      defence: [],
    },
  });
  await db.table("settings").put({ key: "theme", value: "dark" });
  await db.table("meta").put({ key: "diagnostic.start", value: "M2-BPE" });
}

async function snapshot(db: LearningDatabase): Promise<Record<string, unknown[]>> {
  const out: Record<string, unknown[]> = {};
  for (const name of TABLES) {
    const all: unknown[] = await db.table(name).toArray();
    out[name] = all;
  }
  return out;
}

let emptyExportJson: string | null = null;

async function baseExportObject(): Promise<Record<string, unknown> & { tables: Record<string, unknown[]> }> {
  if (emptyExportJson === null) emptyExportJson = await exportAllData(freshDb());
  const parsed: unknown = JSON.parse(emptyExportJson);
  if (!isRecord(parsed) || !isRecord(parsed["tables"])) throw new Error("export must contain tables");
  return parsed as Record<string, unknown> & { tables: Record<string, unknown[]> };
}

describe("AC-G-12 versioned backup round trip with D6 rows", () => {
  it("export has schemaVersion 1 and exactly the 11 tables in contract order", async () => {
    const db = freshDb();
    const parsed: unknown = JSON.parse(await exportAllData(db));
    expect(isRecord(parsed)).toBe(true);
    if (!isRecord(parsed)) return;
    expect(parsed["schemaVersion"]).toBe(1);
    expect(Object.keys(parsed["tables"] as Record<string, unknown>)).toEqual([...TABLES]);
  });

  it("export, import, export is byte-equal with diagnostic and capstone rows", async () => {
    const source = freshDb();
    await populateD6(source, loadDiagnosticItemIds());
    const first = await exportAllData(source);

    const target = freshDb();
    const imported = await importAllData(target, first);
    expect(imported.ok).toBe(true);
    const second = await exportAllData(target);
    expect(second).toBe(first);
    expect(await exportAllData(source)).toBe(first);
  });

  it("the diagnostic attempt row and meta start survive the round trip", async () => {
    const ids = loadDiagnosticItemIds();
    const source = freshDb();
    await populateD6(source, ids);
    const target = freshDb();
    expect((await importAllData(target, await exportAllData(source))).ok).toBe(true);

    const attempts = (await target.table("quizAttempts").toArray()) as unknown[];
    const diagnostic = attempts.find((row) => isRecord(row) && row["moduleId"] === "DIAGNOSTIC");
    expect(isRecord(diagnostic)).toBe(true);
    if (!isRecord(diagnostic)) return;
    expect(diagnostic["quizId"]).toBe("diagnostic-30q");
    expect(Array.isArray(diagnostic["answers"]) ? diagnostic["answers"].length : -1).toBe(ids.length);
    const start = await target.table("meta").get("diagnostic.start");
    expect(isRecord(start) ? start["value"] : undefined).toBe("M2-BPE");
  });

  it("the capstone report row survives unchanged, including unicode and full precision floats", async () => {
    const source = freshDb();
    await populateD6(source, loadDiagnosticItemIds());
    const before = await snapshot(source);
    const target = freshDb();
    expect((await importAllData(target, await exportAllData(source))).ok).toBe(true);
    const after = await snapshot(target);
    expect(after["capstoneSubmissions"]).toEqual(before["capstoneSubmissions"]);
    const row = after["capstoneSubmissions"]?.[0];
    const report = isRecord(row) ? row["report"] : undefined;
    expect(isRecord(report) ? JSON.stringify(report).includes("2.4418123456789012") : false).toBe(true);
    const text = "2.4418123456789012";
    const literal = 2.4418123456789012;
    const lossOf = (r: unknown): unknown => {
      const c = isRecord(r) ? r["lossCurve"] : undefined;
      const p: unknown = Array.isArray(c) ? c[1] : undefined;
      return isRecord(p) ? p["loss"] : undefined;
    };
    const beforeRow = before["capstoneSubmissions"]?.[0];
    const beforeReport = isRecord(beforeRow) ? beforeRow["report"] : undefined;
    const loss = lossOf(report);
    expect(typeof loss).toBe("number");
    expect(Object.is(loss, literal)).toBe(true);
    expect(Object.is(loss, lossOf(beforeReport))).toBe(true);
    expect(Object.is(loss, Number(text))).toBe(true);
    expect(typeof loss === "number" ? loss.toPrecision(17) : "").toBe(text);
    const textKey = isRecord(report) ? report["precisionText"] : undefined;
    expect(typeof textKey).toBe("string");
    expect(textKey).toBe(text);
    const curve = isRecord(report) ? report["lossCurve"] : undefined;
    expect(JSON.stringify(curve)).toContain("2.441812345678901");
    expect(JSON.stringify(curve)).not.toContain(text);
    const ablation = isRecord(report) ? report["ablation"] : undefined;
    expect(isRecord(ablation) ? ablation["predictionText"] : undefined).toBe("LN を外すと悪化する \u{1F600}");
    expect(isRecord(report) ? report["assumption"] : undefined).toBe("結合文字 e\u0301 と 日本語 を含む");
    const parsedExport: unknown = JSON.parse(await exportAllData(target));
    const exportedTables = isRecord(parsedExport) ? parsedExport["tables"] : undefined;
    const exportedRows = isRecord(exportedTables) ? exportedTables["capstoneSubmissions"] : undefined;
    const exportedRow: unknown = Array.isArray(exportedRows) ? exportedRows[0] : undefined;
    const exportedReport = isRecord(exportedRow) ? exportedRow["report"] : undefined;
    expect(Object.is(lossOf(exportedReport), loss)).toBe(true);
  });

  it("every table is restored with the same rows", async () => {
    const source = freshDb();
    await populateD6(source, loadDiagnosticItemIds());
    const target = freshDb();
    expect((await importAllData(target, await exportAllData(source))).ok).toBe(true);
    expect(await snapshot(target)).toEqual(await snapshot(source));
  });

  it("importing over a database that already has other data replaces it entirely", async () => {
    const source = freshDb();
    await populateD6(source, loadDiagnosticItemIds());
    const exported = await exportAllData(source);

    const target = freshDb();
    await target.table("settings").put({ key: "stale", value: "yes" });
    await target.table("meta").put({ key: "diagnostic.start", value: "M7-SCALE" });
    await target.table("capstoneSubmissions").add({ submittedAtMs: 1, report: { stale: true } });
    expect((await importAllData(target, exported)).ok).toBe(true);
    expect(await exportAllData(target)).toBe(exported);
  });

  it("reports counts per table for the imported rows", async () => {
    const source = freshDb();
    await populateD6(source, loadDiagnosticItemIds());
    const target = freshDb();
    const result = await importAllData(target, await exportAllData(source));
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.counts["moduleProgress"]).toBe(8);
    expect(result.counts["quizAttempts"]).toBe(2);
    expect(result.counts["capstoneSubmissions"]).toBe(1);
  });

  it("two exports of the same database are identical", async () => {
    const source = freshDb();
    await populateD6(source, loadDiagnosticItemIds());
    expect(await exportAllData(source)).toBe(await exportAllData(source));
  });
});

describe("D6 persistence shapes are unchanged", () => {
  it("a stored capstone report that fails the capstone schema still imports (import schema is Record<string, unknown>)", async () => {
    const base = await baseExportObject();
    base.tables["capstoneSubmissions"] = [{ id: 1, submittedAtMs: 5, report: { lossCurve: [], note: "invalid on purpose" } }];
    const json = JSON.stringify(base);
    const target = freshDb();
    expect((await importAllData(target, json)).ok).toBe(true);
    expect(await exportAllData(target)).toBe(json);
  });

  it("a capstone report that is not an object is a schema mismatch and leaves the database unchanged", async () => {
    const target = freshDb();
    await populateD6(target, loadDiagnosticItemIds());
    const before = await exportAllData(target);
    for (const bad of ["text", 42, null, [1, 2]]) {
      const base = await baseExportObject();
      base.tables["capstoneSubmissions"] = [{ id: 1, submittedAtMs: 5, report: bad }];
      const result = await importAllData(target, JSON.stringify(base));
      expect(result.ok, JSON.stringify(bad)).toBe(false);
      if (!result.ok) expect(result.error).toBe("schema_mismatch");
      expect(await exportAllData(target)).toBe(before);
    }
  });

  it("schemaVersion 2 is a version mismatch and leaves the database unchanged", async () => {
    const target = freshDb();
    await populateD6(target, loadDiagnosticItemIds());
    const before = await exportAllData(target);
    const base = await baseExportObject();
    base["schemaVersion"] = 2;
    const result = await importAllData(target, JSON.stringify(base));
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).toBe("version_mismatch");
    expect(await exportAllData(target)).toBe(before);
  });

  it("an unknown table is a schema mismatch and a broken JSON is invalid_json", async () => {
    const target = freshDb();
    await populateD6(target, loadDiagnosticItemIds());
    const before = await exportAllData(target);
    const base = await baseExportObject();
    base.tables["diagnosticResults"] = [];
    const unknown = await importAllData(target, JSON.stringify(base));
    expect(unknown.ok).toBe(false);
    if (!unknown.ok) expect(unknown.error).toBe("schema_mismatch");
    const broken = await importAllData(target, "{\"schemaVersion\": 1, \"tables\": ");
    expect(broken.ok).toBe(false);
    if (!broken.ok) expect(broken.error).toBe("invalid_json");
    expect(await exportAllData(target)).toBe(before);
  });
});

describe("X2 import guard holds for all eight modules", () => {
  async function importRows(rows: unknown[]): Promise<{ result: Awaited<ReturnType<typeof importAllData>>; db: LearningDatabase; before: string }> {
    const db = freshDb();
    await db.table("settings").put({ key: "sentinel", value: "kept" });
    const before = await exportAllData(db);
    const base = await baseExportObject();
    base.tables["moduleProgress"] = rows;
    const result = await importAllData(db, JSON.stringify(base));
    return { result, db, before };
  }

  for (const moduleId of EIGHT_MODULES) {
    it(`${moduleId}: passed, retained and mastered rows with an incomplete ladder are rejected and nothing is written`, async () => {
      for (const state of ["passed", "retained", "mastered"] as const) {
        for (const ladder of [
          fullLadder({ quizScore: 0.79 }),
          fullLadder({ implementPassRate: 0.99 }),
          fullLadder({ debugCorrectCount: 5, debugTotalCount: 6 }),
          fullLadder({ deriveCompleted: false }),
          fullLadder({ estimatePassed: false }),
          fullLadder({ defendWritten: false }),
        ]) {
          expect(evaluateLadder(ladder).passed).toBe(false);
          const { result, db, before } = await importRows([
            { moduleId, state, enteredAtMs: 1_700_000_000_000, ladder, updatedAtMs: 1_700_000_000_000 },
          ]);
          expect(result.ok, `${moduleId} ${state}`).toBe(false);
          if (!result.ok) expect(result.error).toBe("schema_mismatch");
          expect(await exportAllData(db)).toBe(before);
        }
      }
    });

    it(`${moduleId}: an in_progress row with an incomplete ladder is accepted and stored as given`, async () => {
      const ladder = fullLadder({ quizScore: 0.95, defendWritten: false });
      const row = { moduleId, state: "in_progress", enteredAtMs: null, ladder, updatedAtMs: 1_700_000_000_000 };
      const { result, db } = await importRows([row]);
      expect(result.ok).toBe(true);
      const stored = await db.table("moduleProgress").get(moduleId);
      expect(stored).toEqual(row);
    });

    it(`${moduleId}: a passed row with a complete ladder is accepted`, async () => {
      const ladder = fullLadder();
      expect(evaluateLadder(ladder).passed).toBe(true);
      const row = { moduleId, state: "passed", enteredAtMs: 1_700_000_000_000, ladder, updatedAtMs: 1_700_000_000_000 };
      const { result, db } = await importRows([row]);
      expect(result.ok).toBe(true);
      expect(await db.table("moduleProgress").get(moduleId)).toEqual(row);
    });
  }

  it("D7: an M5 row recorded as 6 of 6 (raw 8 of 8) is accepted, 5 of 6 is rejected", async () => {
    const good = {
      moduleId: "M5-TRAIN",
      state: "passed",
      enteredAtMs: 1_700_000_000_000,
      ladder: fullLadder({ debugCorrectCount: 6, debugTotalCount: 6 }),
      updatedAtMs: 1_700_000_000_000,
    };
    expect((await importRows([good])).result.ok).toBe(true);
    const bad = { ...good, ladder: fullLadder({ debugCorrectCount: 5, debugTotalCount: 6 }) };
    expect((await importRows([bad])).result.ok).toBe(false);
  });

  it("a mixed import with one bad row among valid rows rejects everything", async () => {
    const rows = EIGHT_MODULES.map((moduleId, index) => ({
      moduleId,
      state: "passed",
      enteredAtMs: 1_700_000_000_000,
      ladder: index === 5 ? fullLadder({ quizScore: 0.5 }) : fullLadder(),
      updatedAtMs: 1_700_000_000_000,
    }));
    const { result, db, before } = await importRows(rows);
    expect(result.ok).toBe(false);
    expect(await exportAllData(db)).toBe(before);
    expect(await db.table("moduleProgress").count()).toBe(0);
  });
});
