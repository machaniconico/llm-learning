export type Confidence = "sure" | "unsure";
export interface QuizAnswer {
  itemId: string;
  correct: boolean;
  confidence: Confidence;
}
export interface QuizScore {
  total: number;
  correctCount: number;
  score: number; // 0..1。total 0 は 0
  passed: boolean; // score >= 0.8 かつ total > 0
  srsItemIds: string[]; // 不正解すべてと「正解だが自信なし」を入力順に
  calibration: {
    sureCorrect: number;
    sureWrong: number;
    unsureCorrect: number;
    unsureWrong: number;
  };
}

export function scoreQuiz(answers: readonly QuizAnswer[]): QuizScore {
  const total = answers.length,
    correctCount = answers.filter((a) => a.correct).length,
    score = correctCount / (total || 1);
  const calibration = {
    sureCorrect: 0,
    sureWrong: 0,
    unsureCorrect: 0,
    unsureWrong: 0,
  };
  for (const a of answers)
    calibration[`${a.confidence}${a.correct ? "Correct" : "Wrong"}`]++;
  return {
    total,
    correctCount,
    score,
    passed: score >= 0.8,
    srsItemIds: answers
      .filter((a) => !a.correct || a.confidence === "unsure")
      .map((a) => a.itemId),
    calibration,
  };
}
