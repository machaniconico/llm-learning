import { zeros, type Matrix } from "./matrix";
export const ropeFrequency = (i: number, d: number, base = 10000) =>
  base ** ((-2 * i) / d);
export function ropeHelixPoint(m: number, i: number, d: number, base = 10000) {
  const angle = m * ropeFrequency(i, d, base);
  return { x: Math.cos(angle), y: Math.sin(angle), z: m };
}
export function applyRope(
  x: Matrix,
  positions: ArrayLike<number>,
  base = 10000,
) {
  if (x.cols % 2 || x.rows !== positions.length)
    throw new RangeError("回転ペア数または位置数が不正です");
  const out = zeros(x.rows, x.cols);
  for (let i = 0; i < x.data.length; i += 2) {
    const { x: c, y: s } = ropeHelixPoint(
      positions[Math.floor(i / x.cols)]!,
      (i % x.cols) / 2,
      x.cols,
      base,
    );
    const a = x.data[i]!,
      b = x.data[i + 1]!;
    out.data[i] = a * c - b * s;
    out.data[i + 1] = a * s + b * c;
  }
  return out;
}
export function ropeDecayCurve(d: number, max: number, base = 10000) {
  return Float64Array.from({ length: max + 1 }, (_, m) => {
    let sum = 0;
    for (let i = 0; i < d / 2; i++) sum += ropeHelixPoint(m, i, d, base).x;
    return (sum * 2) / d;
  });
}
