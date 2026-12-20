import { positive } from "./matrix";
export function standardError(p: number, n: number) {
  positive(n);
  if (!(p >= 0 && p <= 1)) throw new RangeError("比率は0から1の範囲です");
  return Math.sqrt((p * (1 - p)) / n);
}
function checkProbability(...values: number[]) {
  if (values.some((v) => !(v > 0 && v < 1)))
    throw new RangeError("0より大きく1未満の確率を指定してください");
}
// Upper tail for z >= 0. Use the continued fraction for Mills' ratio
// away from zero to avoid cancellation in the small tail.
function upperTail(z: number) {
  const density = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
  if (z >= 2) {
    let r = 0;
    for (let i = 128; i > 0; i--) r = i / (z + r);
    return density / (z + r);
  }
  let term = z,
    sum = z;
  for (let i = 3; i < 61; i += 2) {
    term *= (z * z) / i;
    sum += term;
  }
  return 0.5 - density * sum;
}
export function normalQuantile(p: number) {
  checkProbability(p);
  const tail = Math.min(p, 1 - p);
  let lo = 0,
    hi = 40;
  for (let i = 0; i < 64; i++) {
    const mid = (lo + hi) / 2;
    if (upperTail(mid) > tail) lo = mid;
    else hi = mid;
  }
  return (Math.sign(p - 0.5) * (lo + hi)) / 2;
}
export function requiredSampleSizePerGroup({
  p,
  delta,
  alpha,
  power,
}: {
  p: number;
  delta: number;
  alpha: number;
  power: number;
}) {
  checkProbability(p, alpha, power);
  if (!(Number.isFinite(delta) && delta > 0))
    throw new RangeError("差は正の有限値です");
  const z = normalQuantile(power) - normalQuantile(alpha / 2);
  return Math.ceil((z * z * 2 * p * (1 - p)) / delta ** 2);
}
function successes(data: readonly number[]) {
  if (!data.length || data.some((v) => v !== 0 && v !== 1))
    throw new RangeError("0と1で結果を指定してください");
  return data.reduce((a, b) => a + b, 0);
}
export function unpairedTest(a: readonly number[], b: readonly number[]) {
  const x = successes(a),
    y = successes(b),
    p = (x + y) / (a.length + b.length);
  const se = Math.sqrt(p * (1 - p) * (1 / a.length + 1 / b.length));
  const z = se ? (x / a.length - y / b.length) / se : 0;
  return { z, pValue: 2 * upperTail(Math.abs(z)) };
}
export function pairedCounts(a: readonly number[], b: readonly number[]) {
  const correctA = successes(a);
  successes(b);
  if (a.length !== b.length) throw new RangeError("設問数が異なります");
  let n01 = 0,
    n10 = 0;
  a.forEach((x, i) => {
    if (x < b[i]!) n01++;
    if (x > b[i]!) n10++;
  });
  return { n11: correctA - n10, n10, n01, n00: a.length - correctA - n01 };
}
export function pairedTest(a: readonly number[], b: readonly number[]) {
  const { n01, n10 } = pairedCounts(a, b);
  if (n01 + n10 === 0) throw new RangeError("不一致の設問がありません");
  const statistic = (n01 - n10) ** 2 / (n01 + n10);
  return { statistic, pValue: 2 * upperTail(Math.sqrt(statistic)), n01, n10 };
}
// Mulberry32, local state per experiment.
function randomSource(seed: number) {
  if (!Number.isSafeInteger(seed))
    throw new RangeError("整数の乱数種が必要です");
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}
function interval(
  data: readonly number[],
  resamples: number,
  confidence: number,
  draw: () => number,
) {
  positive(data.length, resamples);
  checkProbability(confidence);
  if (data.some((v) => !Number.isFinite(v)))
    throw new RangeError("有限値が必要です");
  const means = new Float64Array(resamples);
  for (let i = 0; i < resamples; i++) {
    let total = 0;
    for (let j = 0; j < data.length; j++)
      total += data[Math.floor(draw() * data.length)]!;
    means[i] = total / data.length;
  }
  means.sort();
  function quantile(q: number) {
    const x = q * (resamples - 1),
      i = Math.floor(x);
    return means[i]! + (means[Math.ceil(x)]! - means[i]!) * (x - i);
  }
  return {
    lower: quantile((1 - confidence) / 2),
    upper: quantile((1 + confidence) / 2),
    mean: data.reduce((a, b) => a + b, 0) / data.length,
  };
}
export function bootstrapCi(
  data: readonly number[],
  {
    resamples,
    seed,
    confidence = 0.95,
  }: { resamples: number; seed: number; confidence?: number },
) {
  return interval(data, resamples, confidence, randomSource(seed));
}
type CoverageConfig = {
  trueP: number;
  n: number;
  simulations: number;
  resamples: number;
  confidence: number;
  seed: number;
};
type BootstrapInterval = ReturnType<typeof interval> & { covered: boolean };
function simulateCoverage(
  c: CoverageConfig,
  record?: (row: BootstrapInterval) => void,
) {
  positive(c.n, c.simulations);
  standardError(c.trueP, c.n);
  const draw = randomSource(c.seed);
  let hits = 0;
  for (let i = 0; i < c.simulations; i++) {
    const values = Array.from({ length: c.n }, () => Number(draw() < c.trueP));
    const ci = interval(values, c.resamples, c.confidence, draw);
    const covered = ci.lower <= c.trueP && c.trueP <= ci.upper;
    if (covered) hits++;
    record?.({ ...ci, covered });
  }
  return hits / c.simulations;
}

export function bootstrapCoverage(c: CoverageConfig) {
  return simulateCoverage(c);
}
export function bootstrapTrace(c: CoverageConfig) {
  const intervals: BootstrapInterval[] = [];
  const coverage = simulateCoverage(c, (row) => intervals.push(row));
  return { intervals, coverage };
}
