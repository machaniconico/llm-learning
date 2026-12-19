import type { Matrix } from "../../src/numerics/matrix";

export function maxAbsDiffRows(
  actual: Matrix,
  expected: readonly (readonly number[])[],
): number {
  if (actual.rows !== expected.length) {
    return Number.POSITIVE_INFINITY;
  }
  let worst = 0;
  for (let r = 0; r < actual.rows; r += 1) {
    const row = expected[r] ?? [];
    if (row.length !== actual.cols) {
      return Number.POSITIVE_INFINITY;
    }
    for (let c = 0; c < actual.cols; c += 1) {
      const a = actual.data[r * actual.cols + c] as number;
      const e = row[c] as number;
      const diff = Math.abs(a - e);
      if (Number.isNaN(diff)) {
        return Number.POSITIVE_INFINITY;
      }
      worst = Math.max(worst, diff);
    }
  }
  return worst;
}

export function maxAbsDiffMatrices(a: Matrix, b: Matrix): number {
  if (a.rows !== b.rows || a.cols !== b.cols) {
    return Number.POSITIVE_INFINITY;
  }
  let worst = 0;
  for (let i = 0; i < a.data.length; i += 1) {
    const diff = Math.abs((a.data[i] as number) - (b.data[i] as number));
    if (Number.isNaN(diff)) {
      return Number.POSITIVE_INFINITY;
    }
    worst = Math.max(worst, diff);
  }
  return worst;
}

export function rowSums(m: Matrix): number[] {
  const sums: number[] = [];
  for (let r = 0; r < m.rows; r += 1) {
    let total = 0;
    for (let c = 0; c < m.cols; c += 1) {
      total += m.data[r * m.cols + c] as number;
    }
    sums.push(total);
  }
  return sums;
}

export function rowOf(m: Matrix, r: number): number[] {
  return Array.from(m.data.slice(r * m.cols, (r + 1) * m.cols));
}
