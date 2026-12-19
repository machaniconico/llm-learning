// AC-G-01 / AC-G-11 data checks: src/content/quizzes/diagnostic-30q.json has 30 items following the routing table.
// Contract: .omc/r3-1b/domain-contracts.md section 2.3.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const MODULE_IDS = ["M1-AUTOGRAD", "M2-BPE", "M3-ATTN", "M4-GPT", "M5-TRAIN", "M6-SAMPLE", "M7-SCALE", "M8-EVAL"] as const;
const DISTRIBUTION: Record<(typeof MODULE_IDS)[number], number> = {
  "M1-AUTOGRAD": 4,
  "M2-BPE": 3,
  "M3-ATTN": 4,
  "M4-GPT": 4,
  "M5-TRAIN": 4,
  "M6-SAMPLE": 4,
  "M7-SCALE": 4,
  "M8-EVAL": 3,
};

interface Question {
  id: string;
  moduleId: string;
  prompt: string;
  choices: string[];
  correctIndex: number;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function loadQuestions(): Question[] {
  const path = fileURLToPath(new URL("../../src/content/quizzes/diagnostic-30q.json", import.meta.url));
  const raw: unknown = JSON.parse(readFileSync(path, "utf8"));
  if (!isRecord(raw)) throw new Error("diagnostic-30q.json must be a JSON object");
  const questions: unknown = raw["questions"];
  if (!Array.isArray(questions)) throw new Error("diagnostic-30q.json needs a questions array");
  return questions.map((q: unknown, index): Question => {
    if (!isRecord(q)) throw new Error(`question ${index} must be an object`);
    const { id, moduleId, prompt, choices, correctIndex } = q;
    if (typeof id !== "string" || typeof moduleId !== "string" || typeof prompt !== "string") {
      throw new Error(`question ${index} needs string id, moduleId and prompt`);
    }
    if (!Array.isArray(choices) || !choices.every((c) => typeof c === "string")) {
      throw new Error(`question ${index} needs a string[] choices`);
    }
    if (typeof correctIndex !== "number") throw new Error(`question ${index} needs a numeric correctIndex`);
    return { id, moduleId, prompt, choices: choices as string[], correctIndex };
  });
}

describe("diagnostic-30q.json", () => {
  it("has exactly the documented top-level shape", () => {
    const path = fileURLToPath(new URL("../../src/content/quizzes/diagnostic-30q.json", import.meta.url));
    const raw: unknown = JSON.parse(readFileSync(path, "utf8"));
    expect(isRecord(raw)).toBe(true);
    if (isRecord(raw)) expect(Array.isArray(raw["questions"])).toBe(true);
  });

  it("holds exactly 30 questions with unique ids", () => {
    const questions = loadQuestions();
    expect(questions).toHaveLength(30);
    expect(new Set(questions.map((q) => q.id)).size).toBe(30);
    for (const q of questions) expect(q.id.trim().length).toBeGreaterThan(0);
  });

  it("follows the routing distribution: 4,3,4,4,4,4,4,3 for M1 to M8", () => {
    const questions = loadQuestions();
    for (const moduleId of MODULE_IDS) {
      expect(questions.filter((q) => q.moduleId === moduleId), moduleId).toHaveLength(DISTRIBUTION[moduleId]);
    }
    for (const q of questions) expect((MODULE_IDS as readonly string[]).includes(q.moduleId), q.id).toBe(true);
  });

  it("every question has a prompt, at least two distinct choices and a valid correctIndex", () => {
    for (const q of loadQuestions()) {
      expect(q.prompt.trim().length, q.id).toBeGreaterThan(0);
      expect(q.choices.length, q.id).toBeGreaterThanOrEqual(2);
      expect(q.choices.every((c) => c.trim().length > 0), q.id).toBe(true);
      expect(new Set(q.choices).size, `${q.id} choices must be distinct`).toBe(q.choices.length);
      expect(Number.isInteger(q.correctIndex), q.id).toBe(true);
      expect(q.correctIndex, q.id).toBeGreaterThanOrEqual(0);
      expect(q.correctIndex, q.id).toBeLessThan(q.choices.length);
    }
  });
});
