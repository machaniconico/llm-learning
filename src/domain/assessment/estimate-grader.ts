export type EstimateVerdict = "correct" | "partial" | "incorrect" | "rejected";
export interface EstimateInput {
  answer: number;
  expected: number;
  unit: string;
  expectedUnit: string;
  assumption: string;
}
export interface EstimateResult {
  verdict: EstimateVerdict;
  err: number | null;
  reason:
    | "ok"
    | "assumption_required"
    | "non_positive_answer"
    | "non_finite_answer"
    | "unit_mismatch"
    | "invalid_expected";
}

export function gradeEstimate({
  answer: a,
  expected: b,
  assumption,
  unit,
  expectedUnit,
}: EstimateInput): EstimateResult {
  const reason = !assumption.trim()
    ? "assumption_required"
    : !Number.isFinite(b) || b <= 0
      ? "invalid_expected"
      : !Number.isFinite(a)
        ? "non_finite_answer"
        : a <= 0
          ? "non_positive_answer"
          : unit !== expectedUnit
            ? "unit_mismatch"
            : "ok";
  if (reason !== "ok")
    return {
      verdict: reason === "assumption_required" ? "rejected" : "incorrect",
      err: null,
      reason,
    };
  const err = Number(Math.abs(Math.log10(a / b)).toFixed(12));
  return {
    reason,
    err,
    verdict: err <= 0.18 ? "correct" : err <= 0.5 ? "partial" : "incorrect",
  };
}
