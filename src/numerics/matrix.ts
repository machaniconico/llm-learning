export interface Matrix {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float64Array;
} // row-major
export function positive(...dims: number[]) {
  if (dims.some((d) => !Number.isSafeInteger(d) || d <= 0))
    throw new RangeError("正の整数が必要です");
}
export function zeros(rows: number, cols: number): Matrix {
  positive(rows, cols);
  return { rows, cols, data: new Float64Array(rows * cols) };
}
export function matrixFromRows(rows: readonly (readonly number[])[]) {
  const a = zeros(rows.length, rows[0]?.length ?? 0);
  rows.forEach((r, i) => {
    if (r.length !== a.cols) throw new RangeError("列数が不揃いです");
    a.data.set(r, i * a.cols);
  });
  return a;
}
export function matrixToRows(m: Matrix) {
  return Array.from({ length: m.rows }, (_, i) =>
    Array.from(m.data.subarray(i * m.cols, (i + 1) * m.cols)),
  );
}
export function transpose(a: Matrix) {
  const t = zeros(a.cols, a.rows);
  a.data.forEach(
    (v, i) => (t.data[(i % a.cols) * a.rows + Math.floor(i / a.cols)] = v),
  );
  return t;
}
export function matmul(a: Matrix, b: Matrix) {
  if (a.cols !== b.rows) throw new RangeError("内側の次元が一致しません");
  const out = zeros(a.rows, b.cols);
  for (let i = 0; i < a.rows; i++)
    for (let k = 0; k < a.cols; k++)
      for (let j = 0; j < b.cols; j++)
        out.data[i * b.cols + j]! +=
          a.data[i * a.cols + k]! * b.data[k * b.cols + j]!;
  return out;
}
