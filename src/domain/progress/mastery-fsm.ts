export const DAY_MS = 86_400_000;
export type MasteryState =
  "locked" | "available" | "in_progress" | "passed" | "retained" | "mastered";
export interface MasteryRecord {
  state: MasteryState;
  enteredAtMs: number | null; // 現在の状態に入った時刻。passed 以降のみ非 null
}
export interface LadderEvidence {
  deriveCompleted: boolean;
  implementPassRate: number; // 0..1
  debugCorrectCount: number;
  debugTotalCount: number;
  estimatePassed: boolean;
  defendWritten: boolean;
  quizScore: number; // 0..1
}
export type LadderStage =
  "derive" | "implement" | "debug" | "estimate" | "defend" | "quiz";

export type DelayedOutcome =
  | "promoted"
  | "demoted"
  | "kept"
  | "too_early"
  | "not_applicable"
  | "invalid_input";

export type DotLevel = "not-started" | "in-progress" | "passed" | "retained";

export const createMasteryRecord = (met: boolean): MasteryRecord => ({
  state: met ? "available" : "locked",
  enteredAtMs: null,
});
export function toDotLevel(s: MasteryState): DotLevel {
  return s === "available" || s === "locked"
    ? "not-started"
    : s === "in_progress"
      ? "in-progress"
      : s === "passed"
        ? s
        : "retained";
}
export const syncAvailability = (r: MasteryRecord, met: boolean) =>
  toDotLevel(r.state) === "not-started" ? createMasteryRecord(met) : r;
export const startModule = (r: MasteryRecord, _now: number): MasteryRecord =>
  toDotLevel(r.state) === "not-started"
    ? { state: "in_progress", enteredAtMs: null }
    : r;
export function evaluateLadder(e: LadderEvidence) {
  const checks = {
    derive: e.deriveCompleted === true,
    implement: e.implementPassRate === 1,
    debug: e.debugTotalCount > 0 && e.debugCorrectCount === e.debugTotalCount,
    estimate: e.estimatePassed === true,
    defend: e.defendWritten === true,
    quiz: e.quizScore >= 0.8,
  };
  const missing = (Object.keys(checks) as LadderStage[]).filter(
    (k) => !checks[k],
  );
  return { missing, passed: !missing.length };
}
export const isPassedState = (state: MasteryState) =>
  state === "passed" || state === "retained" || state === "mastered";

// Earlier versions could retain a pass after its evidence was overwritten.
// Preserve valid rows verbatim and never infer a pass or a new test date.
export function consistentProgress<
  T extends MasteryRecord & { ladder: LadderEvidence },
>(row: T): T {
  if (!isPassedState(row.state))
    return row.enteredAtMs === null ? row : { ...row, enteredAtMs: null };
  if (row.enteredAtMs === null || !evaluateLadder(row.ladder).passed)
    return { ...row, state: "in_progress", enteredAtMs: null };
  return row;
}

export function applyLadder(
  r: MasteryRecord,
  e: LadderEvidence,
  t: number,
): MasteryRecord {
  if (isPassedState(r.state)) return r;
  return evaluateLadder(e).passed
    ? { state: "passed", enteredAtMs: t }
    : { state: "in_progress", enteredAtMs: null };
}
export function applyDelayedTest(
  record: MasteryRecord,
  { passed }: { passed: boolean },
  now: number,
): { record: MasteryRecord; outcome: DelayedOutcome } {
  if (!Number.isFinite(now)) return { record, outcome: "invalid_input" };
  if (!isPassedState(record.state) || record.enteredAtMs === null)
    return { record, outcome: "not_applicable" };
  const first = record.state === "passed";
  if (now - record.enteredAtMs < (first ? 7 : 30) * DAY_MS)
    return { record, outcome: "too_early" };
  if (first && !passed) return { record, outcome: "kept" };
  return {
    record: {
      state: passed ? (first ? "retained" : "mastered") : "passed",
      enteredAtMs: now,
    },
    outcome: passed
      ? record.state === "mastered"
        ? "kept"
        : "promoted"
      : "demoted",
  };
}
