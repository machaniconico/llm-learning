// AC-G-08 / decision D7: debug rung mapping onto the frozen ladder (debugCorrectCount === debugTotalCount).
// Contract: .omc/r3-1b/domain-contracts.md section 3.2.
import { describe, expect, it } from "vitest";
import {
  DEBUG_REQUIRED_CORRECT,
  debugLabState,
  requiredDebugCorrect,
  scoreDebugAttempt,
} from "../../src/domain/progress/debug-rung";
import {
  applyLadder,
  createMasteryRecord,
  evaluateLadder,
  startModule,
  type LadderEvidence,
} from "../../src/domain/progress/mastery-fsm";

interface Answer {
  caseId: string;
  correct: boolean;
  followUpCorrect?: boolean;
}

function ids(n: number): string[] {
  return Array.from({ length: n }, (_, i) => `case-${i + 1}`);
}

/** The first `correct` cases are answered right, the rest wrong. */
function attempt(caseIds: readonly string[], correct: number): Answer[] {
  return caseIds.map((caseId, index) => ({ caseId, correct: index < correct }));
}

function evidenceFrom(score: { debugCorrectCount: number; debugTotalCount: number }): LadderEvidence {
  return {
    deriveCompleted: true,
    implementPassRate: 1,
    debugCorrectCount: score.debugCorrectCount,
    debugTotalCount: score.debugTotalCount,
    estimatePassed: true,
    defendWritten: true,
    quizScore: 0.9,
  };
}

describe("D7 required counts", () => {
  it("the explicit table lists exactly M1 3, M5 6 and M8 10", () => {
    expect({ ...DEBUG_REQUIRED_CORRECT }).toEqual({ "M1-AUTOGRAD": 3, "M5-TRAIN": 6, "M8-EVAL": 10 });
  });

  it("M1 requires 3 of 3, M5 requires 6 of 8, M8 requires 10 of 12", () => {
    expect(requiredDebugCorrect("M1-AUTOGRAD", 3)).toBe(3);
    expect(requiredDebugCorrect("M5-TRAIN", 8)).toBe(6);
    expect(requiredDebugCorrect("M8-EVAL", 12)).toBe(10);
  });

  it("every other module requires every case", () => {
    for (const moduleId of ["M2-BPE", "M3-ATTN", "M4-GPT", "M6-SAMPLE", "M7-SCALE", "X1-TEST"]) {
      for (const n of [1, 3, 4, 7]) {
        expect(requiredDebugCorrect(moduleId, n), `${moduleId} with ${n} cases`).toBe(n);
      }
    }
  });

  it("the requirement never exceeds the number of cases", () => {
    expect(requiredDebugCorrect("M5-TRAIN", 5)).toBe(5);
    expect(requiredDebugCorrect("M8-EVAL", 9)).toBe(9);
    expect(requiredDebugCorrect("M1-AUTOGRAD", 2)).toBe(2);
  });

  it("invalid case counts return a defined non-negative integer without throwing", () => {
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, 2.5]) {
      expect(() => requiredDebugCorrect("M5-TRAIN", bad)).not.toThrow();
      const value = requiredDebugCorrect("M5-TRAIN", bad);
      expect(Number.isInteger(value) && value >= 0, `case count ${bad}`).toBe(true);
    }
  });
});

describe("D7 recorded evidence: debugTotalCount is the required number, debugCorrectCount is min(correct, required)", () => {
  it("M5 with 6 of 8 correct is recorded as 6 of 6 and passes the frozen debug rung", () => {
    const caseIds = ids(8);
    const score = scoreDebugAttempt("M5-TRAIN", caseIds, attempt(caseIds, 6));
    expect(score.debugTotalCount).toBe(6);
    expect(score.debugCorrectCount).toBe(6);
    expect(score.correctCount).toBe(6);
    expect(score.passed).toBe(true);
    expect(evaluateLadder(evidenceFrom(score)).missing).not.toContain("debug");
  });

  it("M5 with 8 of 8 correct is capped at 6 of 6", () => {
    const caseIds = ids(8);
    const score = scoreDebugAttempt("M5-TRAIN", caseIds, attempt(caseIds, 8));
    expect(score.debugCorrectCount).toBe(6);
    expect(score.debugTotalCount).toBe(6);
    expect(score.correctCount).toBe(8);
    expect(score.passed).toBe(true);
  });

  it("M5 with 5 of 8 correct is recorded as 5 of 6 and fails the debug rung", () => {
    const caseIds = ids(8);
    const score = scoreDebugAttempt("M5-TRAIN", caseIds, attempt(caseIds, 5));
    expect(score.debugCorrectCount).toBe(5);
    expect(score.debugTotalCount).toBe(6);
    expect(score.passed).toBe(false);
    expect(evaluateLadder(evidenceFrom(score)).missing).toContain("debug");
  });

  it("M8 boundary: 10 of 12 passes, 9 of 12 fails, 12 of 12 is capped at 10", () => {
    const caseIds = ids(12);
    const ten = scoreDebugAttempt("M8-EVAL", caseIds, attempt(caseIds, 10));
    expect([ten.debugCorrectCount, ten.debugTotalCount, ten.passed]).toEqual([10, 10, true]);
    const nine = scoreDebugAttempt("M8-EVAL", caseIds, attempt(caseIds, 9));
    expect([nine.debugCorrectCount, nine.debugTotalCount, nine.passed]).toEqual([9, 10, false]);
    const twelve = scoreDebugAttempt("M8-EVAL", caseIds, attempt(caseIds, 12));
    expect([twelve.debugCorrectCount, twelve.debugTotalCount, twelve.passed]).toEqual([10, 10, true]);
    expect(evaluateLadder(evidenceFrom(ten)).missing).not.toContain("debug");
    expect(evaluateLadder(evidenceFrom(nine)).missing).toContain("debug");
  });

  it("M1 boundary: 3 of 3 passes, 2 of 3 fails", () => {
    const caseIds = ids(3);
    const three = scoreDebugAttempt("M1-AUTOGRAD", caseIds, attempt(caseIds, 3));
    expect([three.debugCorrectCount, three.debugTotalCount, three.passed]).toEqual([3, 3, true]);
    const two = scoreDebugAttempt("M1-AUTOGRAD", caseIds, attempt(caseIds, 2));
    expect([two.debugCorrectCount, two.debugTotalCount, two.passed]).toEqual([2, 3, false]);
  });

  it("modules without a special rule need every case: n passes, n minus 1 fails", () => {
    for (const moduleId of ["M2-BPE", "M3-ATTN", "M4-GPT", "M6-SAMPLE", "M7-SCALE"]) {
      const caseIds = ids(4);
      const all = scoreDebugAttempt(moduleId, caseIds, attempt(caseIds, 4));
      expect([all.debugCorrectCount, all.debugTotalCount, all.passed], moduleId).toEqual([4, 4, true]);
      const missing = scoreDebugAttempt(moduleId, caseIds, attempt(caseIds, 3));
      expect([missing.debugCorrectCount, missing.debugTotalCount, missing.passed], moduleId).toEqual([3, 4, false]);
      expect(evaluateLadder(evidenceFrom(missing)).missing).toContain("debug");
    }
  });

  it("zero correct answers is recorded without passing", () => {
    const caseIds = ids(8);
    const score = scoreDebugAttempt("M5-TRAIN", caseIds, attempt(caseIds, 0));
    expect([score.debugCorrectCount, score.debugTotalCount, score.passed]).toEqual([0, 6, false]);
  });

  it("debugCorrectCount never exceeds debugTotalCount", () => {
    for (const [moduleId, n] of [["M1-AUTOGRAD", 3], ["M5-TRAIN", 8], ["M8-EVAL", 12], ["M4-GPT", 5]] as const) {
      const caseIds = ids(n);
      for (let correct = 0; correct <= n; correct += 1) {
        const score = scoreDebugAttempt(moduleId, caseIds, attempt(caseIds, correct));
        expect(score.debugCorrectCount).toBeLessThanOrEqual(score.debugTotalCount);
        expect(score.correctCount).toBe(correct);
      }
    }
  });
});

describe("D7 only each case's first answer counts", () => {
  it("a wrong first answer is not repaired by a later right answer", () => {
    const caseIds = ids(3);
    const answers: Answer[] = [
      { caseId: "case-1", correct: false },
      { caseId: "case-1", correct: true },
      { caseId: "case-2", correct: true },
      { caseId: "case-3", correct: true },
    ];
    const score = scoreDebugAttempt("M1-AUTOGRAD", caseIds, answers);
    expect(score.correctCount).toBe(2);
    expect(score.passed).toBe(false);
  });

  it("a right first answer is not spoiled by a later wrong answer", () => {
    const caseIds = ids(3);
    const answers: Answer[] = [
      { caseId: "case-1", correct: true },
      { caseId: "case-1", correct: false },
      { caseId: "case-1", correct: false },
      { caseId: "case-2", correct: true },
      { caseId: "case-3", correct: true },
    ];
    const score = scoreDebugAttempt("M1-AUTOGRAD", caseIds, answers);
    expect(score.correctCount).toBe(3);
    expect(score.passed).toBe(true);
  });

  it("repeated right answers to one case never count twice", () => {
    const caseIds = ids(3);
    const answers: Answer[] = Array.from({ length: 6 }, () => ({ caseId: "case-1", correct: true }));
    const score = scoreDebugAttempt("M1-AUTOGRAD", caseIds, answers);
    expect(score.correctCount).toBe(1);
    expect(score.answeredCount).toBe(1);
    expect(score.passed).toBe(false);
  });

  it("unanswered cases count as wrong and unknown case ids are ignored", () => {
    const caseIds = ids(8);
    const answers: Answer[] = [
      ...attempt(caseIds, 8).slice(0, 5),
      { caseId: "not-a-case", correct: true },
      { caseId: "also-not-a-case", correct: true },
    ];
    const score = scoreDebugAttempt("M5-TRAIN", caseIds, answers);
    expect(score.correctCount).toBe(5);
    expect(score.answeredCount).toBe(5);
    expect(score.caseCount).toBe(8);
    expect(score.passed).toBe(false);
  });

  it("malformed answer entries are ignored without throwing", () => {
    const caseIds = ids(3);
    const answers: unknown[] = [null, 3, "case-1", {}, { caseId: 1, correct: true }, { caseId: "case-1", correct: "yes" }];
    expect(() => scoreDebugAttempt("M1-AUTOGRAD", caseIds, answers as never)).not.toThrow();
    const score = scoreDebugAttempt("M1-AUTOGRAD", caseIds, answers as never);
    expect(score.correctCount).toBe(0);
    expect(score.passed).toBe(false);
  });

  it("does not mutate frozen inputs", () => {
    const caseIds = Object.freeze(ids(3));
    const answers = Object.freeze(attempt(caseIds, 3).map((a) => Object.freeze(a)));
    expect(scoreDebugAttempt("M1-AUTOGRAD", caseIds, answers).passed).toBe(true);
  });

  it("an empty case list can never pass", () => {
    const score = scoreDebugAttempt("M5-TRAIN", [], []);
    expect(score.passed).toBe(false);
    expect(score.debugCorrectCount).toBeLessThanOrEqual(score.debugTotalCount);
  });
});

describe("D7 M5 follow-up question is recorded but not counted", () => {
  it("follow-up correctness never changes the pass decision or the counts", () => {
    const caseIds = ids(8);
    const allFollowUpsWrong = attempt(caseIds, 6).map((a): Answer => ({ ...a, followUpCorrect: false }));
    const allFollowUpsRight = attempt(caseIds, 5).map((a): Answer => ({ ...a, followUpCorrect: true }));
    const wrong = scoreDebugAttempt("M5-TRAIN", caseIds, allFollowUpsWrong);
    expect([wrong.correctCount, wrong.debugCorrectCount, wrong.debugTotalCount, wrong.passed]).toEqual([6, 6, 6, true]);
    expect(wrong.followUpCorrectCount).toBe(0);
    const right = scoreDebugAttempt("M5-TRAIN", caseIds, allFollowUpsRight);
    expect([right.correctCount, right.debugCorrectCount, right.debugTotalCount, right.passed]).toEqual([5, 5, 6, false]);
    expect(right.followUpCorrectCount).toBe(8);
  });

  it("only the first answer's follow-up is recorded", () => {
    const caseIds = ids(3);
    const answers: Answer[] = [
      { caseId: "case-1", correct: true, followUpCorrect: true },
      { caseId: "case-1", correct: true, followUpCorrect: false },
      { caseId: "case-2", correct: true, followUpCorrect: false },
      { caseId: "case-2", correct: true, followUpCorrect: true },
    ];
    const score = scoreDebugAttempt("M5-TRAIN", caseIds, answers);
    expect(score.followUpCorrectCount).toBe(1);
  });
});

describe("D7 raw counts for labProgress.state", () => {
  it("records the raw counts as numbers under fixed keys", () => {
    const caseIds = ids(8);
    const answers = attempt(caseIds, 7).map((a, index): Answer => ({ ...a, followUpCorrect: index < 3 }));
    const state = debugLabState(scoreDebugAttempt("M5-TRAIN", caseIds, answers));
    expect(state).toEqual({
      debugRawCorrect: 7,
      debugCaseCount: 8,
      debugAnswered: 8,
      debugRequired: 6,
      debugFollowUpCorrect: 3,
    });
  });

  it("raw counts keep the uncapped value while the ladder evidence is capped", () => {
    const caseIds = ids(12);
    const score = scoreDebugAttempt("M8-EVAL", caseIds, attempt(caseIds, 12));
    expect(debugLabState(score)["debugRawCorrect"]).toBe(12);
    expect(score.debugCorrectCount).toBe(10);
  });

  it("every value is a JSON number so it fits labProgress.state", () => {
    const caseIds = ids(3);
    const state = debugLabState(scoreDebugAttempt("M1-AUTOGRAD", caseIds, attempt(caseIds, 2)));
    for (const value of Object.values(state)) expect(Number.isFinite(value)).toBe(true);
    expect(JSON.parse(JSON.stringify(state))).toEqual(state);
  });
});

describe("D7 a failed attempt leaves in_progress and a fresh attempt is allowed", () => {
  it("M5: 5 of 8 stays in_progress, a fresh 6 of 8 attempt passes the module ladder", () => {
    const caseIds = ids(8);
    const started = startModule(createMasteryRecord(true), 1_000);
    expect(started.state).toBe("in_progress");

    const failed = scoreDebugAttempt("M5-TRAIN", caseIds, attempt(caseIds, 5));
    const afterFail = applyLadder(started, evidenceFrom(failed), 2_000);
    expect(afterFail.state).toBe("in_progress");
    expect(afterFail.enteredAtMs).toBeNull();

    const fresh = scoreDebugAttempt("M5-TRAIN", caseIds, attempt(caseIds, 6));
    const afterFresh = applyLadder(afterFail, evidenceFrom(fresh), 3_000);
    expect(afterFresh.state).toBe("passed");
    expect(afterFresh.enteredAtMs).toBe(3_000);
  });

  it("scoring has no memory: the same answers always give the same score", () => {
    const caseIds = ids(8);
    const answers = attempt(caseIds, 6);
    expect(scoreDebugAttempt("M5-TRAIN", caseIds, answers)).toEqual(scoreDebugAttempt("M5-TRAIN", caseIds, answers));
  });
});
