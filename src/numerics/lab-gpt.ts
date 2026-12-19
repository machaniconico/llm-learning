import { countParams, gptShapeTrace } from "./gpt";
export function inspectGpt(
  { B, T, d, h, L, V }: Record<"B" | "T" | "d" | "h" | "L" | "V", number>,
  tieWeights: boolean,
) {
  if (d % h)
    throw new RangeError(
      "表現の幅 d を割り切れるヘッド数 h を選んでください。",
    );
  const config = {
    batch: B,
    seqLen: T,
    contextLength: T,
    dModel: d,
    numHeads: h,
    numLayers: L,
    vocabSize: V,
    tieWeights,
    bias: true,
  };
  const counts = countParams(config);
  if (!Number.isSafeInteger(counts.total))
    throw new RangeError("パラメータ数が大きすぎます。");
  const rows = [
    { name: "wte", label: "単語埋め込み", params: counts.wte, multiplier: 1 },
    { name: "wpe", label: "位置埋め込み", params: counts.wpe, multiplier: 1 },
    {
      name: "block",
      label: "ブロック",
      params: counts.blockEach,
      multiplier: L,
    },
    { name: "ln_f", label: "最終正規化", params: counts.lnF, multiplier: 1 },
  ];
  if (!tieWeights)
    rows.push({
      name: "lm_head",
      label: "出力層",
      params: counts.lmHead,
      multiplier: 1,
    });
  // All layers have identical shapes. Trace one block even for a very deep model.
  const shapes = gptShapeTrace({ ...config, numLayers: 1 }).map(
    ({ shape, name }) => ({ name: name.replace(/^block0\./, ""), shape }),
  );
  return {
    rows,
    shapes,
    total: counts.total,
    totals: rows.map((r) => r.params * r.multiplier),
  };
}
