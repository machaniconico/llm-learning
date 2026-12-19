import { describe, expect, it } from "vitest";
import {
  scoreQuiz,
  type QuizAnswer,
} from "../../src/domain/assessment/quiz-scorer";

function answers(spec: [boolean, "sure" | "unsure"][]): QuizAnswer[] {
  return spec.map(([correct, confidence], i) => ({
    itemId: `q${i + 1}`,
    correct,
    confidence,
  }));
}

describe("quiz scorer: 80 percent gate", () => {
  it("passes at exactly 8 of 10", () => {
    const spec: [boolean, "sure" | "unsure"][] = Array.from(
      { length: 10 },
      (_, i) => [i < 8, "sure"],
    );
    const out = scoreQuiz(answers(spec));
    expect(out.total).toBe(10);
    expect(out.correctCount).toBe(8);
    expect(out.score).toBeCloseTo(0.8, 12);
    expect(out.passed).toBe(true);
  });

  it("fails at 7 of 9", () => {
    const spec: [boolean, "sure" | "unsure"][] = Array.from(
      { length: 9 },
      (_, i) => [i < 7, "sure"],
    );
    const out = scoreQuiz(answers(spec));
    expect(out.passed).toBe(false);
    expect(out.score).toBeCloseTo(7 / 9, 12);
  });

  it("passes at 4 of 5 and fails at 3 of 5", () => {
    const four = answers([
      [true, "sure"],
      [true, "sure"],
      [true, "sure"],
      [true, "sure"],
      [false, "sure"],
    ]);
    const three = answers([
      [true, "sure"],
      [true, "sure"],
      [true, "sure"],
      [false, "sure"],
      [false, "sure"],
    ]);
    expect(scoreQuiz(four).passed).toBe(true);
    expect(scoreQuiz(three).passed).toBe(false);
  });

  it("handles an empty quiz without passing", () => {
    expect(scoreQuiz([])).toEqual({
      total: 0,
      correctCount: 0,
      score: 0,
      passed: false,
      srsItemIds: [],
      calibration: {
        sureCorrect: 0,
        sureWrong: 0,
        unsureCorrect: 0,
        unsureWrong: 0,
      },
    });
  });
});

describe("quiz scorer: SRS registration and calibration", () => {
  it("queues wrong answers and unsure-but-correct answers in input order", () => {
    const out = scoreQuiz(
      answers([
        [true, "sure"],
        [true, "unsure"],
        [false, "sure"],
        [false, "unsure"],
        [true, "sure"],
      ]),
    );
    expect(out.srsItemIds).toEqual(["q2", "q3", "q4"]);
    expect(out.calibration).toEqual({
      sureCorrect: 2,
      sureWrong: 1,
      unsureCorrect: 1,
      unsureWrong: 1,
    });
  });

  it("queues nothing when everything is correct and sure", () => {
    const out = scoreQuiz(
      answers([
        [true, "sure"],
        [true, "sure"],
      ]),
    );
    expect(out.srsItemIds).toEqual([]);
    expect(out.passed).toBe(true);
    expect(out.score).toBe(1);
  });
});
