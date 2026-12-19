import { positive } from "./matrix";
export interface AdamWHyper {
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  weightDecay: number;
}
export interface AdamWState {
  m: Float64Array;
  v: Float64Array;
  t: number;
}
export function createAdamWState(size: number): AdamWState {
  positive(size);
  return { m: new Float64Array(size), v: new Float64Array(size), t: 0 };
}
export function adamwStep(
  params: Float64Array,
  grads: Float64Array,
  state: AdamWState,
  hyper: AdamWHyper,
) {
  const { lr, beta1, beta2, eps, weightDecay } = hyper;
  if (
    [grads, state.m, state.v].some((a) => a.length !== params.length) ||
    !Number.isInteger(state.t) ||
    state.t < 0 ||
    [lr, beta1, beta2, eps, weightDecay].some(
      (x) => !Number.isFinite(x) || x < 0,
    ) ||
    beta1 >= 1 ||
    beta2 >= 1 ||
    eps === 0
  )
    throw new RangeError("AdamWの次元または設定を確認してください");
  const t = state.t + 1;
  const m = grads.map((g, i) => beta1 * state.m[i]! + (1 - beta1) * g);
  const v = grads.map((g, i) => beta2 * state.v[i]! + (1 - beta2) * g * g);
  return {
    params: params.map((p, i) => {
      const mh = m[i]! / (1 - beta1 ** t),
        vh = v[i]! / (1 - beta2 ** t);
      return p - lr * weightDecay * p - (lr * mh) / (Math.sqrt(vh) + eps);
    }),
    state: { m, v, t },
  };
}
export function learningRate(
  step: number,
  c: {
    peakLr: number;
    warmupSteps: number;
    totalSteps: number;
    minLr?: number;
  },
) {
  const { peakLr, warmupSteps, totalSteps, minLr = 0 } = c;
  if (
    [step, peakLr, warmupSteps, totalSteps, minLr].some(
      (x) => x < 0 || !Number.isFinite(x),
    ) ||
    totalSteps <= warmupSteps
  )
    throw new RangeError("学習率の設定を確認してください");
  if (step < warmupSteps) return (peakLr * step) / warmupSteps;
  const fraction = Math.min(
    1,
    (step - warmupSteps) / (totalSteps - warmupSteps),
  );
  return minLr + 0.5 * (peakLr - minLr) * (1 + Math.cos(Math.PI * fraction));
}
export function clipGlobalNorm(
  grads: readonly Float64Array[],
  maxNorm: number,
) {
  if (!(maxNorm > 0 && Number.isFinite(maxNorm)))
    throw new RangeError("上限は正の有限値です");
  let norm = 0;
  for (const a of grads) for (const g of a) norm = Math.hypot(norm, g);
  const scale = norm > maxNorm ? maxNorm / norm : 1;
  return { grads: grads.map((a) => a.map((x) => x * scale)), norm };
}
