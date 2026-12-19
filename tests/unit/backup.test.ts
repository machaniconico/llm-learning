import "fake-indexeddb/auto";
import { afterEach, describe, expect, it } from "vitest";
import {
  CURRENT_SCHEMA_VERSION,
  exportAllData,
  importAllData,
} from "../../src/persistence/backup";
import {
  LearningDatabase,
  TABLE_NAMES,
} from "../../src/persistence/database";

const ladder = {
  deriveCompleted: true,
  implementPassRate: 1,
  debugCorrectCount: 3,
  debugTotalCount: 4,
  estimatePassed: false,
  defendWritten: true,
  quizScore: 0.75,
};

function sampleTables(): Record<string, Record<string, unknown>[]> {
  return {
    moduleProgress: [
      {
        moduleId: "M3-ATTN",
        state: "in_progress",
        enteredAtMs: null,
        ladder,
        updatedAtMs: 1_700_000_000_000,
      },
    ],
    quizAttempts: [
      {
        id: 1,
        moduleId: "M3-ATTN",
        quizId: "m3-attention",
        answers: [{ itemId: "q1", correct: true, confidence: "unsure" }],
        score: 0.8,
        attemptedAtMs: 1_700_000_100_000,
      },
      {
        id: 2,
        moduleId: "M3-ATTN",
        quizId: "m3-attention",
        answers: [{ itemId: "q1", correct: false, confidence: "sure" }],
        score: 0.2,
        attemptedAtMs: 1_700_000_200_000,
      },
    ],
    exerciseAttempts: [
      {
        id: 4,
        exerciseId: "m3-attention",
        passedTests: 8,
        totalTests: 9,
        durationMs: 1234.5,
        attemptedAtMs: 1_700_000_300_000,
      },
    ],
    codeDrafts: [
      {
        exerciseId: "m3-attention",
        code: "def f():\n    return '日本語'\n",
        updatedAtMs: 1_700_000_400_000,
      },
    ],
    labProgress: [
      {
        labId: "attention-rope",
        missionStep: 2,
        completed: false,
        state: { m: 256, variant: "gqa", wide: true },
        updatedAtMs: 1_700_000_500_000,
      },
    ],
    predictionLogs: [
      {
        id: 3,
        experimentId: "ablate-mask",
        predictionText: "loss goes up",
        choice: "worse",
        predictedAt: 1_700_000_600_000,
        revealedAt: 1_700_000_600_500,
      },
      {
        id: 9,
        experimentId: "ablate-scale",
        predictionText: "same",
        choice: "equal",
        predictedAt: 1_700_000_700_000,
        revealedAt: null,
      },
    ],
    reviewCards: [
      {
        id: "q1",
        moduleId: "M3-ATTN",
        source: "quiz",
        stage: 1,
        lapses: 2,
        dueAtMs: 1_700_000_800_000,
        lastReviewedAtMs: 1_700_000_750_000,
      },
      {
        id: "seed-1",
        moduleId: "M3-ATTN",
        source: "seed",
        stage: 0,
        lapses: 0,
        dueAtMs: 1_700_000_900_000,
        lastReviewedAtMs: null,
      },
    ],
    reviewEvents: [
      {
        id: 5,
        cardId: "q1",
        rating: "good",
        reviewedAtMs: 1_700_000_750_000,
        stageBefore: 0,
        stageAfter: 1,
        dueAtMs: 1_700_000_800_000,
        lapsesAfter: 2,
      },
    ],
    capstoneSubmissions: [
      {
        id: 6,
        submittedAtMs: 1_700_001_000_000,
        report: { note: "draft", ratio: 1.25, nested: { a: [1, 2, 3] } },
      },
    ],
    settings: [
      { key: "theme", value: "dark" },
      { key: "reducedMotion", value: true },
    ],
    meta: [
      { key: "installedAtMs", value: 1_700_000_000_000 },
      { key: "lastBackupName", value: null },
    ],
  };
}

let counter = 0;
const opened: LearningDatabase[] = [];

function freshDb(): LearningDatabase {
  counter += 1;
  const db = new LearningDatabase(`llm-learning-test-${counter}`);
  opened.push(db);
  return db;
}

async function seed(
  db: LearningDatabase,
  tables: Record<string, Record<string, unknown>[]>,
): Promise<void> {
  for (const name of TABLE_NAMES) {
    await db.table(name).bulkPut(tables[name] ?? []);
  }
}

afterEach(async () => {
  while (opened.length > 0) {
    const db = opened.pop();
    if (db) {
      db.close();
      await db.delete();
    }
  }
});

function failWritesOnTable(db: LearningDatabase, tableName: string): () => void {
  const proto = Object.getPrototypeOf(db.table(tableName)) as Record<
    string,
    (...args: unknown[]) => unknown
  >;
  const originals = new Map<string, (...args: unknown[]) => unknown>();
  for (const method of ["bulkPut", "bulkAdd", "put", "add"]) {
    const original = proto[method];
    if (!original) {
      continue;
    }
    originals.set(method, original);
    proto[method] = function (this: { name: string }, ...args: unknown[]) {
      if (this.name === tableName) {
        return Promise.reject(new Error("injected write failure"));
      }
      return original.apply(this, args);
    };
  }
  return () => {
    for (const [method, fn] of originals) {
      proto[method] = fn;
    }
  };
}

describe("P1 persistence: schema", () => {
  it("defines exactly the eleven documented tables in order", () => {
    expect([...TABLE_NAMES]).toEqual([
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
    ]);
    const db = freshDb();
    expect(db.tables.map((t) => t.name).sort()).toEqual(
      [...TABLE_NAMES].sort(),
    );
  });

  it("uses the shared llm-learning database name by default", () => {
    const db = new LearningDatabase();
    expect(db.name).toBe("llm-learning");
    db.close();
  });

  it("pins the backup schema version", () => {
    expect(CURRENT_SCHEMA_VERSION).toBe(1);
  });
});

describe("AC-G-12 export / import round trip", () => {
  it("exports a deterministic envelope with all eleven tables", async () => {
    const db = freshDb();
    const json = await exportAllData(db);
    const parsed = JSON.parse(json) as {
      schemaVersion: number;
      tables: Record<string, unknown[]>;
    };
    expect(parsed.schemaVersion).toBe(1);
    expect(Object.keys(parsed)).toEqual(["schemaVersion", "tables"]);
    expect(Object.keys(parsed.tables)).toEqual([...TABLE_NAMES]);
    for (const rows of Object.values(parsed.tables)) {
      expect(rows).toEqual([]);
    }
    expect(await exportAllData(db)).toBe(json);
  });

  it("round trips export -> import -> export byte for byte", async () => {
    const source = freshDb();
    await seed(source, sampleTables());
    const first = await exportAllData(source);

    const target = freshDb();
    const result = await importAllData(target, first);
    expect(result.ok).toBe(true);
    const second = await exportAllData(target);
    expect(second).toBe(first);

    const again = await importAllData(target, second);
    expect(again.ok).toBe(true);
    expect(await exportAllData(target)).toBe(first);
  });

  it("restores every row of every table, including auto-increment ids", async () => {
    const source = freshDb();
    const tables = sampleTables();
    await seed(source, tables);
    const target = freshDb();
    const result = await importAllData(target, await exportAllData(source));
    expect(result.ok).toBe(true);
    if (result.ok) {
      for (const name of TABLE_NAMES) {
        expect(result.counts[name]).toBe((tables[name] ?? []).length);
      }
    }
    for (const name of TABLE_NAMES) {
      const rows = await target.table(name).toArray();
      expect(rows.length).toBe((tables[name] ?? []).length);
    }
    const ids = (await target.table("predictionLogs").toArray())
      .map((r: { id: number }) => r.id)
      .sort((a: number, b: number) => a - b);
    expect(ids).toEqual([3, 9]);
  });

  it("orders rows by primary key regardless of insertion order", async () => {
    const forward = freshDb();
    const backward = freshDb();
    const tables = sampleTables();
    await seed(forward, tables);
    const reversed: Record<string, Record<string, unknown>[]> = {};
    for (const name of TABLE_NAMES) {
      reversed[name] = [...(tables[name] ?? [])].reverse();
    }
    await seed(backward, reversed);
    expect(await exportAllData(backward)).toBe(await exportAllData(forward));
  });

  it("replaces existing data instead of merging", async () => {
    const source = freshDb();
    await seed(source, sampleTables());
    const target = freshDb();
    await target.table("settings").put({ key: "stale", value: "x" });
    await target.table("moduleProgress").put({
      moduleId: "OLD",
      state: "available",
      enteredAtMs: null,
      ladder,
      updatedAtMs: 1,
    });
    const result = await importAllData(target, await exportAllData(source));
    expect(result.ok).toBe(true);
    expect(await target.table("settings").get("stale")).toBeUndefined();
    expect(await target.table("moduleProgress").get("OLD")).toBeUndefined();
    expect(await exportAllData(target)).toBe(await exportAllData(source));
  });

  it("keeps newly added rows consistent after a restore (ids keep counting up)", async () => {
    const source = freshDb();
    await seed(source, sampleTables());
    const target = freshDb();
    await importAllData(target, await exportAllData(source));
    const newId = await target.table("predictionLogs").add({
      experimentId: "later",
      predictionText: "p",
      choice: "c",
      predictedAt: 1,
      revealedAt: null,
    });
    expect(Number(newId)).toBeGreaterThan(9);
  });
});

describe("P1 persistence: rejects bad input without touching data", () => {
  async function seededDb() {
    const db = freshDb();
    await seed(db, sampleTables());
    return { db, before: await exportAllData(db) };
  }

  it.each([
    ["truncated JSON", '{"schemaVersion": 1, "tables": {'],
    ["empty string", ""],
    ["plain text", "not json at all"],
  ])("reports invalid_json for %s", async (_label, text) => {
    const { db, before } = await seededDb();
    const result = await importAllData(db, text);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toBe("invalid_json");
    }
    expect(await exportAllData(db)).toBe(before);
  });

  it.each([1.5, 0, 2, -1, 99])(
    "reports version_mismatch for schemaVersion %s",
    async (version) => {
      const { db, before } = await seededDb();
      const payload = JSON.parse(before) as Record<string, unknown>;
      payload.schemaVersion = version;
      const result = await importAllData(db, JSON.stringify(payload));
      expect(result.ok).toBe(false);
      if (!result.ok) {
        expect(result.error).toBe("version_mismatch");
      }
      expect(await exportAllData(db)).toBe(before);
    },
  );

  it("reports schema_mismatch for structurally wrong documents", async () => {
    const { db, before } = await seededDb();
    const good = JSON.parse(before) as {
      schemaVersion: number;
      tables: Record<string, Record<string, unknown>[]>;
    };
    const variants: Record<string, unknown> = {
      "JSON null": null,
      "JSON array": [],
      "bare number": 7,
      "missing schemaVersion": { tables: good.tables },
      "string schemaVersion": { schemaVersion: "1", tables: good.tables },
      "missing tables": { schemaVersion: 1 },
      "missing one table": {
        schemaVersion: 1,
        tables: Object.fromEntries(
          Object.entries(good.tables).filter(([name]) => name !== "meta"),
        ),
      },
      "unknown table": {
        schemaVersion: 1,
        tables: { ...good.tables, surprise: [] },
      },
      "table is not an array": {
        schemaVersion: 1,
        tables: { ...good.tables, settings: { key: "a" } },
      },
      "invalid mastery state": {
        schemaVersion: 1,
        tables: {
          ...good.tables,
          moduleProgress: [
            { ...(good.tables.moduleProgress?.[0] ?? {}), state: "bogus" },
          ],
        },
      },
      "row without primary key": {
        schemaVersion: 1,
        tables: { ...good.tables, settings: [{ value: "no key" }] },
      },
      "wrong value type": {
        schemaVersion: 1,
        tables: {
          ...good.tables,
          reviewCards: [
            { ...(good.tables.reviewCards?.[0] ?? {}), stage: "three" },
          ],
        },
      },
    };
    for (const [label, payload] of Object.entries(variants)) {
      const result = await importAllData(db, JSON.stringify(payload));
      expect(result.ok, label).toBe(false);
      if (!result.ok) {
        expect(result.error, label).toBe("schema_mismatch");
      }
      expect(await exportAllData(db), label).toBe(before);
    }
  });

  it("rolls back every table when a late write fails", async () => {
    const source = freshDb();
    await seed(source, sampleTables());
    const payload = await exportAllData(source);

    const target = freshDb();
    await target.table("settings").put({ key: "keep-me", value: "yes" });
    await target.table("codeDrafts").put({
      exerciseId: "keep-draft",
      code: "x = 1",
      updatedAtMs: 5,
    });
    const before = await exportAllData(target);

    const restore = failWritesOnTable(target, "meta");
    let result;
    try {
      result = await importAllData(target, payload);
    } finally {
      restore();
    }
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toBe("write_failed");
    }
    expect(await exportAllData(target)).toBe(before);
    expect(await target.table("settings").get("keep-me")).toBeDefined();
    expect(await target.table("moduleProgress").count()).toBe(0);
  });
});
