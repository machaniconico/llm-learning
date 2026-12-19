import { mkdirSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  INDEPENDENT_MUTANTS,
  applyReplacement,
  referenceImplSource,
} from "../helpers/independent-mutants";
import { readRootJson } from "../helpers/files";
import { rootPath } from "../helpers/paths";
import { runHiddenTests, type HiddenTestReport } from "../helpers/python";

interface Exercise {
  id: string;
  starterCode: string;
  referenceSolution: string;
  hiddenTests: string;
  mutants: { id: string; description: string; code: string }[];
}

const exercise = readRootJson<Exercise>(
  "src/content/exercises/m3-attention.json",
);

const SLOW = 300_000;

function killed(report: HiddenTestReport): boolean {
  return report.loadError === null && report.passed < report.total;
}

describe("AC-G-03 the reference solution passes every hidden test", () => {
  it("passes 100 percent of at least eight tests", async () => {
    const { report } = await runHiddenTests(
      exercise.referenceSolution,
      exercise.hiddenTests,
    );
    expect(report.loadError).toBeNull();
    expect(report.total).toBeGreaterThanOrEqual(8);
    expect(report.passed).toBe(report.total);
    expect(report.results.every((r) => r.passed)).toBe(true);
  }, SLOW);

  it("does not pass with the unfinished starter code", async () => {
    const { report } = await runHiddenTests(
      exercise.starterCode,
      exercise.hiddenTests,
    );
    expect(report.loadError === null && report.passed === report.total).toBe(false);
  }, SLOW);
});

describe("AC-G-04 / AC-M3: shipped mutants are all killed", () => {
  it("ships at least five importable mutants that the hidden tests reject", async () => {
    expect(exercise.mutants.length).toBeGreaterThanOrEqual(5);
    const table: Record<string, { killedBy: string[]; passed: number; total: number }> = {};
    const survivors: string[] = [];
    for (const mutant of exercise.mutants) {
      const { report } = await runHiddenTests(mutant.code, exercise.hiddenTests);
      expect(report.loadError, `${mutant.id} must import cleanly`).toBeNull();
      table[mutant.id] = {
        killedBy: report.results.filter((r) => !r.passed).map((r) => r.name),
        passed: report.passed,
        total: report.total,
      };
      if (!killed(report)) {
        survivors.push(mutant.id);
      }
    }
    mkdirSync(rootPath("test-results"), { recursive: true });
    writeFileSync(
      rootPath("test-results", "mutant-kill-table.json"),
      `${JSON.stringify(table, null, 2)}\n`,
      "utf8",
    );
    expect(survivors).toEqual([]);
  }, SLOW);
});

describe("AC-G-04 independent bugs written by the test author are killed too", () => {
  it("accepts an independently written correct implementation", async () => {
    const { report } = await runHiddenTests(
      referenceImplSource(),
      exercise.hiddenTests,
    );
    expect(report.loadError).toBeNull();
    expect(report.passed).toBe(report.total);
  }, SLOW);

  it.each(INDEPENDENT_MUTANTS.map((m) => [m.id, m] as const))(
    "kills independent mutant %s",
    async (_id, mutant) => {
      const code = applyReplacement(referenceImplSource(), mutant);
      const { report } = await runHiddenTests(code, exercise.hiddenTests);
      expect(report.loadError, `${mutant.id} imports`).toBeNull();
      expect(
        killed(report),
        `${mutant.id} (${mutant.description}) survived ${report.passed}/${report.total}`,
      ).toBe(true);
    },
    SLOW,
  );
});

describe("AC-G-05 / AC-G-06 grading is deterministic and fast", () => {
  it("returns identical results across three consecutive runs", async () => {
    const runs: HiddenTestReport[] = [];
    for (let i = 0; i < 3; i += 1) {
      const { report } = await runHiddenTests(
        exercise.referenceSolution,
        exercise.hiddenTests,
      );
      runs.push(report);
    }
    expect(runs[1]).toEqual(runs[0]);
    expect(runs[2]).toEqual(runs[0]);
    const mutant = exercise.mutants[0];
    if (!mutant) {
      throw new Error("no mutant to compare");
    }
    const first = await runHiddenTests(mutant.code, exercise.hiddenTests);
    const second = await runHiddenTests(mutant.code, exercise.hiddenTests);
    const third = await runHiddenTests(mutant.code, exercise.hiddenTests);
    expect(second.report).toEqual(first.report);
    expect(third.report).toEqual(first.report);
  }, SLOW);

  it("finishes the Tier A hidden tests within 10 seconds", async () => {
    const { run } = await runHiddenTests(
      exercise.referenceSolution,
      exercise.hiddenTests,
    );
    expect(run.code).toBe(0);
    expect(run.durationMs).toBeLessThan(10_000);
  }, SLOW);
});
