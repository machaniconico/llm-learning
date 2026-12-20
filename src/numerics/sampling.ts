import { positive } from "./matrix";
import { kvCacheBytes } from "./cost-models";
function temperatureWeights(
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
  normalize(weights);
  return weights;
}

function normalize(weights: number[]) {
  const sum = weights.reduce((a, b) => a + b, 0);
  weights.forEach((w, i) => (weights[i] = w / sum));
}

// All indices refer to the original logits, including ties.
function filterCandidates(
  weights: number[],
  k: number,
  p: number,
  trace: boolean,
) {
  const order = weights.map((_, i) => i);
  const compare = (a: number, b: number) => weights[b]! - weights[a]! || a - b;
  order.sort(compare);
  const ranked = trace ? order.slice() : [];
  const excludedByK = k > 0 ? order.splice(k) : [];
  if (excludedByK.length) {
    for (const i of excludedByK) weights[i] = 0;
    normalize(weights);
  }
  const afterTopK = trace ? weights.slice() : [];
  const cumulative: number[] = [],
    excludedByP: number[] = [];
  if (p < 1 || trace) {
    order.sort(compare);
    let mass = 0;
    for (const i of order) {
      const w = weights[i]!;
      if (p < 1 && mass >= p) {
        weights[i] = 0;
        if (trace) excludedByP.push(i);
      }
      mass += w;
      if (trace) cumulative.push(mass);
    }
    if (p < 1) normalize(weights);
  }
  return {
    ranked,
    excludedByK,
    afterTopK,
    topKOrder: order,
    cumulative,
    excludedByP,
    afterTopP: weights,
  };
}

export function probabilities(
  logits: number[],
  temperature: number,
  k: number,
  p: number,
) {
  const weights = temperatureWeights(logits, temperature, k, p);
  if (temperature === 0) return weights;
  return filterCandidates(weights, k, p, false).afterTopP;
}

/** Distributions stay in input order. Cumulative mass follows topKOrder. */
export function samplingTrace(
  logits: number[],
  temperature: number,
  k: number,
  p: number,
) {
  const afterTemperature = temperatureWeights(logits, temperature, k, p);
  return {
    logits: logits.slice(),
    original: temperatureWeights(logits, 1, 0, 1),
    afterTemperature,
    ...filterCandidates(afterTemperature.slice(), k, p, true),
  };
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
