// AC-G-11 / decision section 5: diagnostic routing table.
// Contract: .omc/r3-1b/domain-contracts.md section 3.1.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  DIAGNOSTIC_ITEM_COUNTS,
  DIAGNOSTIC_MODULE_ORDER,
  DIAGNOSTIC_REQUIRED_CORRECT,
  routeDiagnostic,
} from "../../src/domain/curriculum/diagnostic-router";

type ModuleId = (typeof DIAGNOSTIC_MODULE_ORDER)[number];

interface ItemRef {
  id: string;
  moduleId: string;
}

interface Answer {
  itemId: string;
  correct: boolean;
  confidence: "sure" | "unsure";
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function loadItems(): ItemRef[] {
  const path = fileURLToPath(new URL("../../src/content/quizzes/diagnostic-30q.json", import.meta.url));
  const raw: unknown = JSON.parse(readFileSync(path, "utf8"));
  if (!isRecord(raw)) throw new Error("diagnostic-30q.json must be an object");
  const questions: unknown = raw["questions"];
  if (!Array.isArray(questions)) throw new Error("diagnostic-30q.json must contain a questions array");
  return questions.map((q: unknown): ItemRef => {
    if (!isRecord(q) || typeof q["id"] !== "string" || typeof q["moduleId"] !== "string") {
      throw new Error("every diagnostic question needs string id and moduleId");
    }
    return { id: q["id"], moduleId: q["moduleId"] };
  });
}

function groupByModule(items: readonly ItemRef[]): Map<string, ItemRef[]> {
  const map = new Map<string, ItemRef[]>();
  for (const item of items) {
    const list = map.get(item.moduleId) ?? [];
    list.push(item);
    map.set(item.moduleId, list);
  }
  return map;
}

/** correctPlan[m] items (in file order) answered correctly, the rest answered wrongly (or omitted). */
function buildAnswers(
  items: readonly ItemRef[],
  correctPlan: Readonly<Record<ModuleId, number>>,
  options: { omitWrong?: boolean } = {},
): Answer[] {
  const byModule = groupByModule(items);
  const out: Answer[] = [];
  for (const moduleId of DIAGNOSTIC_MODULE_ORDER) {
    const list = byModule.get(moduleId) ?? [];
    const k = correctPlan[moduleId];
    list.forEach((item, index) => {
      const correct = index < k;
      if (!correct && options.omitWrong === true) return;
      out.push({ itemId: item.id, correct, confidence: index % 2 === 0 ? "sure" : "unsure" });
    });
  }
  return out;
}

function planWhere(start: number): Record<ModuleId, number> {
  const plan = {} as Record<ModuleId, number>;
  DIAGNOSTIC_MODULE_ORDER.forEach((moduleId, index) => {
    if (index < start) plan[moduleId] = DIAGNOSTIC_REQUIRED_CORRECT[moduleId];
    else if (index === start) plan[moduleId] = DIAGNOSTIC_REQUIRED_CORRECT[moduleId] - 1;
    else plan[moduleId] = DIAGNOSTIC_ITEM_COUNTS[moduleId];
  });
  return plan;
}

function planAll(value: (m: ModuleId) => number): Record<ModuleId, number> {
  const plan = {} as Record<ModuleId, number>;
  for (const moduleId of DIAGNOSTIC_MODULE_ORDER) plan[moduleId] = value(moduleId);
  return plan;
}

function deepFreeze<T>(value: T): T {
  if (typeof value === "object" && value !== null && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value as Record<string, unknown>)) deepFreeze(child);
  }
  return value;
}

describe("AC-G-11 routing table constants", () => {
  it("module order is M1 to M8 study order", () => {
    expect([...DIAGNOSTIC_MODULE_ORDER]).toEqual([
      "M1-AUTOGRAD",
      "M2-BPE",
      "M3-ATTN",
      "M4-GPT",
      "M5-TRAIN",
      "M6-SAMPLE",
      "M7-SCALE",
      "M8-EVAL",
    ]);
  });

  it("thresholds and item counts match decision section 5", () => {
    expect(DIAGNOSTIC_MODULE_ORDER.map((m) => DIAGNOSTIC_REQUIRED_CORRECT[m])).toEqual([3, 2, 3, 3, 3, 3, 3, 2]);
    expect(DIAGNOSTIC_MODULE_ORDER.map((m) => DIAGNOSTIC_ITEM_COUNTS[m])).toEqual([4, 3, 4, 4, 4, 4, 4, 3]);
    const total = DIAGNOSTIC_MODULE_ORDER.reduce((sum, m) => sum + DIAGNOSTIC_ITEM_COUNTS[m], 0);
    expect(total).toBe(30);
  });
});

describe("AC-G-11 routeDiagnostic on the shipped diagnostic items", () => {
  it("the shipped items follow the routing table distribution", () => {
    const byModule = groupByModule(loadItems());
    for (const moduleId of DIAGNOSTIC_MODULE_ORDER) {
      expect(byModule.get(moduleId)?.length, moduleId).toBe(DIAGNOSTIC_ITEM_COUNTS[moduleId]);
    }
  });

  it("every start point is reachable: first uncleared module in M1 to M8 order", () => {
    const items = loadItems();
    DIAGNOSTIC_MODULE_ORDER.forEach((moduleId, start) => {
      const route = routeDiagnostic(items, buildAnswers(items, planWhere(start)));
      expect(route.startModuleId, `start ${moduleId}`).toBe(moduleId);
      route.perModule.forEach((row, index) => {
        expect(row.moduleId).toBe(DIAGNOSTIC_MODULE_ORDER[index]);
        expect(row.required).toBe(DIAGNOSTIC_REQUIRED_CORRECT[row.moduleId]);
        expect(row.total).toBe(DIAGNOSTIC_ITEM_COUNTS[row.moduleId]);
        if (index < start) expect(row.cleared, `${row.moduleId} cleared`).toBe(true);
        if (index === start) expect(row.cleared, `${row.moduleId} not cleared`).toBe(false);
      });
    });
  });

  it("later modules being cleared does not move the start point past an uncleared earlier one", () => {
    const items = loadItems();
    const plan = planAll((m) => DIAGNOSTIC_ITEM_COUNTS[m]);
    plan["M1-AUTOGRAD"] = 2;
    expect(routeDiagnostic(items, buildAnswers(items, plan)).startModuleId).toBe("M1-AUTOGRAD");
  });

  it("clearing every module exactly at its threshold routes to capstone", () => {
    const items = loadItems();
    const route = routeDiagnostic(items, buildAnswers(items, planAll((m) => DIAGNOSTIC_REQUIRED_CORRECT[m])));
    expect(route.startModuleId).toBe("capstone");
    expect(route.perModule.every((row) => row.cleared)).toBe(true);
  });

  it("answering everything correctly routes to capstone", () => {
    const items = loadItems();
    const route = routeDiagnostic(items, buildAnswers(items, planAll((m) => DIAGNOSTIC_ITEM_COUNTS[m])));
    expect(route.startModuleId).toBe("capstone");
  });

  it("M1 boundary: 3 of 4 clears, 2 of 4 does not", () => {
    const items = loadItems();
    const plan = planAll(() => 0);
    plan["M1-AUTOGRAD"] = 3;
    const cleared = routeDiagnostic(items, buildAnswers(items, plan));
    expect(cleared.perModule[0]?.cleared).toBe(true);
    expect(cleared.startModuleId).toBe("M2-BPE");
    plan["M1-AUTOGRAD"] = 2;
    const notCleared = routeDiagnostic(items, buildAnswers(items, plan));
    expect(notCleared.perModule[0]?.cleared).toBe(false);
    expect(notCleared.startModuleId).toBe("M1-AUTOGRAD");
  });

  it("M2 boundary: 2 of 3 clears, 1 of 3 does not", () => {
    const items = loadItems();
    const base = planAll(() => 0);
    base["M1-AUTOGRAD"] = 3;
    base["M2-BPE"] = 2;
    const cleared = routeDiagnostic(items, buildAnswers(items, base));
    expect(cleared.perModule[1]?.cleared).toBe(true);
    expect(cleared.startModuleId).toBe("M3-ATTN");
    base["M2-BPE"] = 1;
    const notCleared = routeDiagnostic(items, buildAnswers(items, base));
    expect(notCleared.perModule[1]?.cleared).toBe(false);
    expect(notCleared.startModuleId).toBe("M2-BPE");
  });

  it("M8 boundary: 2 of 3 clears (capstone), 1 of 3 starts at M8", () => {
    const items = loadItems();
    const plan = planAll((m) => DIAGNOSTIC_REQUIRED_CORRECT[m]);
    expect(routeDiagnostic(items, buildAnswers(items, plan)).startModuleId).toBe("capstone");
    plan["M8-EVAL"] = 1;
    expect(routeDiagnostic(items, buildAnswers(items, plan)).startModuleId).toBe("M8-EVAL");
  });

  it("each 4-item module needs exactly 3: boundary for M3 to M7", () => {
    const items = loadItems();
    for (const moduleId of ["M3-ATTN", "M4-GPT", "M5-TRAIN", "M6-SAMPLE", "M7-SCALE"] as const) {
      const index = DIAGNOSTIC_MODULE_ORDER.indexOf(moduleId);
      // planWhere: earlier modules at threshold, this module one below it, later modules fully correct
      const plan = planWhere(index);
      expect(routeDiagnostic(items, buildAnswers(items, plan)).startModuleId, `${moduleId} with 2`).toBe(moduleId);
      plan[moduleId] = 3;
      // exactly at the threshold: every module is now cleared, so the learner goes to capstone
      expect(routeDiagnostic(items, buildAnswers(items, plan)).startModuleId, `${moduleId} with 3`).toBe("capstone");
    }
  });

  it("unanswered items count as wrong", () => {
    const items = loadItems();
    const plan = planWhere(3);
    const withWrong = routeDiagnostic(items, buildAnswers(items, plan));
    const withOmitted = routeDiagnostic(items, buildAnswers(items, plan, { omitWrong: true }));
    expect(withOmitted).toEqual(withWrong);
    expect(withOmitted.startModuleId).toBe("M4-GPT");
  });

  it("unknown item ids are ignored", () => {
    const items = loadItems();
    const plan = planWhere(4);
    const base = buildAnswers(items, plan);
    const noisy: Answer[] = [
      ...base,
      ...Array.from({ length: 12 }, (_, i): Answer => ({ itemId: `no-such-item-${i}`, correct: true, confidence: "sure" })),
    ];
    expect(routeDiagnostic(items, noisy)).toEqual(routeDiagnostic(items, base));
    expect(routeDiagnostic(items, noisy).startModuleId).toBe("M5-TRAIN");
  });

  it("duplicate item ids never raise a module's correct count", () => {
    const items = loadItems();
    const byModule = groupByModule(items);
    const m2 = byModule.get("M2-BPE") ?? [];
    const first = m2[0];
    const second = m2[1];
    if (first === undefined || second === undefined) throw new Error("M2 needs at least two items");
    const m1 = byModule.get("M1-AUTOGRAD") ?? [];
    const m1Correct: Answer[] = m1.slice(0, 3).map((item) => ({ itemId: item.id, correct: true, confidence: "sure" }));
    // one distinct correct M2 item repeated many times: M2 must stay uncleared (needs 2 distinct)
    const repeated: Answer[] = [
      ...m1Correct,
      ...Array.from({ length: 5 }, (): Answer => ({ itemId: first.id, correct: true, confidence: "sure" })),
    ];
    const notCleared = routeDiagnostic(items, repeated);
    expect(notCleared.startModuleId).toBe("M2-BPE");
    expect(notCleared.perModule[1]?.correct ?? 99).toBeLessThanOrEqual(1);
    // two distinct correct items, one of them repeated: counts as exactly 2 and clears M2
    const cleared = routeDiagnostic(items, [
      ...m1Correct,
      { itemId: first.id, correct: true, confidence: "sure" },
      { itemId: second.id, correct: true, confidence: "sure" },
      { itemId: second.id, correct: true, confidence: "unsure" },
    ]);
    expect(cleared.perModule[1]?.cleared).toBe(true);
    expect(cleared.perModule[1]?.correct).toBe(2);
    expect(cleared.startModuleId).toBe("M3-ATTN");
  });

  it("confidence is recorded elsewhere and does not affect routing", () => {
    const items = loadItems();
    const answers = buildAnswers(items, planWhere(5));
    const allSure = answers.map((a): Answer => ({ ...a, confidence: "sure" }));
    const allUnsure = answers.map((a): Answer => ({ ...a, confidence: "unsure" }));
    const withoutConfidence = answers.map((a) => ({ itemId: a.itemId, correct: a.correct }));
    const reference = routeDiagnostic(items, allSure);
    expect(routeDiagnostic(items, allUnsure)).toEqual(reference);
    expect(routeDiagnostic(items, withoutConfidence)).toEqual(reference);
    expect(reference.startModuleId).toBe("M6-SAMPLE");
  });

  it("an empty submission returns M1 without throwing", () => {
    const items = loadItems();
    expect(() => routeDiagnostic(items, [])).not.toThrow();
    const route = routeDiagnostic(items, []);
    expect(route.startModuleId).toBe("M1-AUTOGRAD");
    expect(route.perModule).toHaveLength(8);
    expect(route.perModule.every((row) => row.correct === 0 && !row.cleared)).toBe(true);
  });

  it("malformed submissions return M1 without throwing", () => {
    const items = loadItems();
    const first = items[0];
    if (first === undefined) throw new Error("diagnostic items are empty");
    const malformed: unknown[] = [
      null,
      undefined,
      "answers",
      42,
      true,
      {},
      { answers: [] },
      [null],
      [undefined],
      [{}],
      [[]],
      ["a", 1, null],
      [{ itemId: 1, correct: true }],
      [{ itemId: first.id }],
      [{ itemId: first.id, correct: "true" }],
      [{ itemId: first.id, correct: 1 }],
      [{ correct: true }],
    ];
    for (const bad of malformed) {
      expect(() => routeDiagnostic(items, bad), JSON.stringify(bad) ?? "undefined").not.toThrow();
      expect(routeDiagnostic(items, bad).startModuleId, JSON.stringify(bad) ?? "undefined").toBe("M1-AUTOGRAD");
    }
  });

  it("malformed entries do not stop valid entries from being counted", () => {
    const items = loadItems();
    const answers: unknown[] = [null, 7, "x", ...buildAnswers(items, planWhere(2)), {}];
    expect(routeDiagnostic(items, answers).startModuleId).toBe("M3-ATTN");
  });

  it("works with no item list without throwing", () => {
    expect(() => routeDiagnostic([], [])).not.toThrow();
    expect(routeDiagnostic([], []).startModuleId).toBe("M1-AUTOGRAD");
  });

  it("is pure: frozen inputs are accepted and repeated calls agree", () => {
    const items = loadItems();
    const answers = buildAnswers(items, planWhere(6));
    deepFreeze(items);
    deepFreeze(answers);
    const a = routeDiagnostic(items, answers);
    const b = routeDiagnostic(items, answers);
    expect(a).toEqual(b);
    expect(a.startModuleId).toBe("M7-SCALE");
  });

  it("the order of answers does not matter", () => {
    const items = loadItems();
    const answers = buildAnswers(items, planWhere(4));
    const reversed = [...answers].reverse();
    expect(routeDiagnostic(items, reversed)).toEqual(routeDiagnostic(items, answers));
  });
});
