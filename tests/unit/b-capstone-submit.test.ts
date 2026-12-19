// AC-CAP-03 and decision D6: capstone submit stores nothing on invalid input; valid input is stored as a report row.
// Contract: .omc/r3-1b/domain-contracts.md section 3.4.
import "fake-indexeddb/auto";
import { afterEach, describe, expect, it } from "vitest";
import { validateCapstoneReport } from "../../src/domain/assessment/capstone-schema";
import { LearningDatabase } from "../../src/persistence/database";
import { submitCapstone } from "../../src/persistence/capstone";

const opened: LearningDatabase[] = [];
let counter = 0;

function freshDb(): LearningDatabase {
  counter += 1;
  const db = new LearningDatabase(`b-capstone-submit-${process.pid}-${counter}-${Math.random().toString(36).slice(2)}`);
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

function validReport(): Record<string, unknown> {
  return {
    lossCurve: [
      { step: 0, loss: 5.5321 },
      { step: 50, loss: 3.1207 },
      { step: 100, loss: 2.4418 },
    ],
    ablation: {
      experimentId: "m4-ablation-layernorm",
      predictionText: "LN を外すと損失が下がりにくいと予測する",
      choice: "b-greater",
      predictedAt: 1_700_000_100_000,
      revealedAt: 1_700_000_100_250,
    },
    estimate: { value: 6.4, unit: "GiB" },
    measurement: { value: 7.1, unit: "GiB" },
    assumption: "fp16 の重みとオプティマイザ状態だけを数える",
    defence: [1, 2, 3, 4, 5].map((n) => ({
      promptId: `defence-${n}`,
      answer: `回答 ${n}`,
      ratings: [{ itemId: `rubric-${n}`, rating: 2 }],
    })),
  };
}

async function rows(db: LearningDatabase): Promise<Record<string, unknown>[]> {
  const all: unknown[] = await db.table("capstoneSubmissions").toArray();
  return all.map((row) => {
    if (typeof row !== "object" || row === null) throw new Error("capstoneSubmissions row must be an object");
    return row as Record<string, unknown>;
  });
}

describe("capstone submit: valid input", () => {
  it("stores exactly one row with the validated report and the supplied time", async () => {
    const db = freshDb();
    const result = await submitCapstone(db, validReport(), 1_700_000_200_000);
    expect(result.ok).toBe(true);
    const stored = await rows(db);
    expect(stored).toHaveLength(1);
    const row = stored[0];
    expect(row?.["submittedAtMs"]).toBe(1_700_000_200_000);
    expect(row?.["report"]).toEqual(validReport());
    if (result.ok) {
      expect(typeof result.id).toBe("number");
      expect(row?.["id"]).toBe(result.id);
      expect(result.report).toEqual(validReport());
    }
  });

  it("the stored report passes the schema again, so a reload shows no error state", async () => {
    const db = freshDb();
    await submitCapstone(db, validReport(), 1_700_000_200_000);
    const stored = await rows(db);
    expect(validateCapstoneReport(stored[0]?.["report"]).ok).toBe(true);
  });

  it("a second valid submission is appended and the first row is unchanged", async () => {
    const db = freshDb();
    const first = await submitCapstone(db, validReport(), 1_700_000_200_000);
    const later = validReport();
    later["assumption"] = "別の仮定";
    const second = await submitCapstone(db, later, 1_700_000_300_000);
    expect(first.ok && second.ok).toBe(true);
    const stored = await rows(db);
    expect(stored).toHaveLength(2);
    expect(stored[0]?.["submittedAtMs"]).toBe(1_700_000_200_000);
    expect(stored[1]?.["submittedAtMs"]).toBe(1_700_000_300_000);
    expect((stored[1]?.["report"] as Record<string, unknown>)["assumption"]).toBe("別の仮定");
  });

  it("a divergence above 1.5 with a cause is stored including the cause", async () => {
    const db = freshDb();
    const report = validReport();
    report["estimate"] = { value: 1, unit: "GiB" };
    report["measurement"] = { value: 3, unit: "GiB" };
    report["trimmedCause"] = "活性化のメモリを数えていなかった";
    const result = await submitCapstone(db, report, 1_700_000_200_000);
    expect(result.ok).toBe(true);
    const stored = await rows(db);
    expect((stored[0]?.["report"] as Record<string, unknown>)["trimmedCause"]).toBe("活性化のメモリを数えていなかった");
  });
});

describe("capstone submit: invalid input stores nothing", () => {
  async function expectNoWrite(input: unknown, group: string | null): Promise<void> {
    const db = freshDb();
    const result = await submitCapstone(db, input, 1_700_000_200_000);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.errors.length).toBeGreaterThan(0);
      if (group !== null) {
        const pattern = new RegExp(`^${group}(?:$|[.\\[])`);
        expect(
          result.errors.some((e) => pattern.test(e.path)),
          JSON.stringify(result.errors),
        ).toBe(true);
      }
    }
    expect(await rows(db)).toHaveLength(0);
  }

  it("empty loss curve", async () => {
    const report = validReport();
    report["lossCurve"] = [];
    await expectNoWrite(report, "lossCurve");
  });

  it("ablation revealed before it was predicted", async () => {
    const report = validReport();
    report["ablation"] = {
      experimentId: "m4-ablation-layernorm",
      predictionText: "予測",
      choice: "b-greater",
      predictedAt: 2000,
      revealedAt: 1999,
    };
    await expectNoWrite(report, "ablation");
  });

  it("divergence above 1.5 without a cause", async () => {
    const report = validReport();
    report["estimate"] = { value: 1, unit: "GiB" };
    report["measurement"] = { value: 1.6, unit: "GiB" };
    await expectNoWrite(report, "trimmedCause");
  });

  it("empty assumption", async () => {
    const report = validReport();
    report["assumption"] = "   ";
    await expectNoWrite(report, "assumption");
  });

  it("four defence answers", async () => {
    const report = validReport();
    report["defence"] = (report["defence"] as unknown[]).slice(0, 4);
    await expectNoWrite(report, "defence");
  });

  it("non-object input", async () => {
    await expectNoWrite(null, null);
    await expectNoWrite("report", null);
  });

  it("an invalid submission after a valid one leaves the stored history untouched", async () => {
    const db = freshDb();
    await submitCapstone(db, validReport(), 1_700_000_200_000);
    const before = await rows(db);
    const bad = validReport();
    bad["lossCurve"] = [{ step: 0, loss: 1 }];
    const result = await submitCapstone(db, bad, 1_700_000_300_000);
    expect(result.ok).toBe(false);
    expect(await rows(db)).toEqual(before);
  });
});
