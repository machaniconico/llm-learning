export const DEBUG_REQUIRED_CORRECT: Readonly<Record<string, number>> = {
  "M1-AUTOGRAD": 3,
  "M5-TRAIN": 6,
  "M8-EVAL": 10,
};
export function requiredDebugCorrect(moduleId: string, n: number) {
  return Number.isInteger(n) && n > 0
    ? Math.min(
        n,
        Object.hasOwn(DEBUG_REQUIRED_CORRECT, moduleId)
          ? DEBUG_REQUIRED_CORRECT[moduleId]!
          : n,
      )
    : 0;
}
export interface DebugAnswer {
  caseId: string;
  correct: boolean;
  followUpCorrect?: boolean;
}
export function scoreDebugAttempt(
  moduleId: string,
  caseIds: readonly string[],
  answers: readonly DebugAnswer[],
) {
  const cases = new Set(
    Array.isArray(caseIds)
      ? caseIds.filter((id) => typeof id === "string")
      : [],
  );
  const caseCount = cases.size,
    required = requiredDebugCorrect(moduleId, caseCount);
  let correctCount = 0,
    followUpCorrectCount = 0;
  for (const a of Array.isArray(answers) ? answers : []) {
    if (typeof a?.correct !== "boolean" || !cases.delete(a.caseId)) continue;
    if (a.correct) correctCount++;
    if (a.followUpCorrect === true) followUpCorrectCount++;
  }
  return {
    moduleId,
    caseCount,
    required,
    answeredCount: caseCount - cases.size,
    correctCount,
    followUpCorrectCount,
    debugCorrectCount: Math.min(correctCount, required),
    debugTotalCount: required,
    passed: required > 0 && correctCount >= required,
  };
}
export type DebugAttemptScore = ReturnType<typeof scoreDebugAttempt>;
export function debugLabState(s: DebugAttemptScore): Record<string, number> {
  return {
    debugRawCorrect: s.correctCount,
    debugCaseCount: s.caseCount,
    debugAnswered: s.answeredCount,
    debugRequired: s.required,
    debugFollowUpCorrect: s.followUpCorrectCount,
  };
}
