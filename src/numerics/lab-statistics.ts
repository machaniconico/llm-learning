import {
  pairedTest,
  requiredSampleSizePerGroup,
  standardError,
  unpairedTest,
} from "./stats";
export function studyError(n: number, p: number) {
  const counts = [n, 2 * n, 4 * n];
  return { counts, errors: counts.map((size) => standardError(p, size)) };
}
export function powerEstimate({
  p,
  diff,
  alpha,
  power,
}: Record<"p" | "diff" | "alpha" | "power", number>) {
  if (diff >= 1 || power <= alpha) return null;
  const result = requiredSampleSizePerGroup({ p, delta: diff, alpha, power });
  return Number.isSafeInteger(result) && result > 0 ? result : null;
}
export function compareModels(a: number[], b: number[]) {
  const pooled = unpairedTest(a, b);
  const matched = pairedTest(a, b);
  return { pooled, matched };
}
