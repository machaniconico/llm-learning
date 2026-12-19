import { matrixFromRows } from "./matrix";
import { applyRope } from "./rope";
import { scaledDotProductAttention } from "./attention";

// A single question at position 2 attends to all three keys. Width 2 keeps
// the rotation visible and distinct from the width-32 text heatmap.
function example(seed: number) {
  let state = seed;
  function sample() {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return Math.round(state / 2 ** 30 - 2);
  }
  const pair = () => [sample(), sample()];
  return { seed, q: pair(), keys: [pair(), pair(), pair()] };
}
const inputs = example(1729);
export const withRotation = { ...inputs, rotate: true };
export const withoutRotation = { ...inputs, rotate: false };

function measure({ q, keys, rotate }: typeof withRotation) {
  const query = matrixFromRows([q]);
  const k = matrixFromRows(keys);
  // Select the middle key with a one-hot value vector.
  const { weights, output } = scaledDotProductAttention(
    rotate ? applyRope(query, [2]) : query,
    rotate ? applyRope(k, [0, 1, 2]) : k,
    matrixFromRows([[0], [1], [0]]),
  );
  return { middle: output.data[0]!, weights: Array.from(weights.data) };
}

export function compareRotations() {
  const a = measure(withRotation);
  const b = measure(withoutRotation);
  const direction =
    a.middle > b.middle
      ? "a-greater"
      : a.middle < b.middle
        ? "b-greater"
        : "equal";
  return { a, b, direction } as const;
}
