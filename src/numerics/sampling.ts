import { positive } from "./matrix";
import { kvCacheBytes } from "./cost-models";
export function probabilities(
  logits: number[],
  temperature: number,
  k: number,
  p: number,
) {
  if (
    !logits.length ||
    logits.some((x) => Number.isNaN(x) || x === Infinity) ||
    logits.every((x) => x === -Infinity) ||
    !Number.isFinite(temperature) ||
    temperature < 0 ||
    !Number.isInteger(k) ||
    k < 0 ||
    !(p > 0 && p <= 1)
  )
    throw new RangeError("温度、候補数、確率と入力値を確認してください");
  const best = logits.reduce(
    (index, x, i) => (x > logits[index]! ? i : index),
    0,
  );
  if (temperature === 0) return logits.map((_, i) => Number(i === best));
  const max = logits[best]! / temperature;
  const weights = logits.map((x) =>
    Math.exp(
      Number.isFinite(max)
        ? x / temperature - max
        : (x - logits[best]!) / temperature,
    ),
  );
  function normalize() {
    const sum = weights.reduce((a, b) => a + b, 0);
    weights.forEach((w, i) => (weights[i] = w / sum));
  }
  normalize();
  const order = weights.map((_, i) => i);
  const compare = (a: number, b: number) => weights[b]! - weights[a]! || a - b;
  order.sort(compare);
  if (k > 0 && k < order.length) {
    for (const i of order.splice(k)) weights[i] = 0;
    normalize();
  }
  if (p < 1) {
    order.sort(compare);
    let mass = 0;
    for (const i of order) {
      if (mass >= p) weights[i] = 0;
      else mass += weights[i]!;
    }
    normalize();
  }
  return weights;
}
export function kvCacheOpCounts(seqLen: number) {
  positive(seqLen);
  return { withoutCache: (seqLen * (seqLen + 1)) / 2, withCache: seqLen };
}
export function kvSimulation(
  step: number,
  tokens: number,
  layers: number,
  dModel: number,
) {
  if (step > tokens) throw new RangeError("ステップが系列長を超えています");
  const counts =
    step === 0 ? { withoutCache: 0, withCache: 0 } : kvCacheOpCounts(step);
  const bytes = kvCacheBytes(
    {
      variant: "mha",
      layers,
      dModel,
      numHeads: 1,
      headDim: dModel,
      bytesPerElement: 2,
    },
    { batch: 1, seqLen: tokens },
  );
  return { ...counts, bytes };
}
