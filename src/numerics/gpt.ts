import { positive } from "./matrix";
export interface GptConfig {
  vocabSize: number;
  contextLength: number;
  dModel: number;
  numLayers: number;
  numHeads: number;
  dFF?: number;
  tieWeights: boolean;
  bias: boolean;
}
export const GPT2_SMALL: GptConfig = {
  vocabSize: 50257,
  contextLength: 1024,
  dModel: 768,
  numLayers: 12,
  numHeads: 12,
  dFF: 3072,
  tieWeights: true,
  bias: true,
};
export interface ParamBreakdown {
  wte: number;
  wpe: number;
  blockEach: number;
  blocks: number;
  lnF: number;
  lmHead: number;
  total: number;
}
type Dimensions = Omit<GptConfig, "tieWeights" | "bias">;
function width(c: Dimensions) {
  const f = c.dFF ?? 4 * c.dModel;
  positive(
    c.vocabSize,
    c.contextLength,
    c.dModel,
    c.numLayers,
    c.numHeads,
    c.dModel / c.numHeads,
    f,
  );
  return f;
}
export function blockParams(c: GptConfig) {
  const d = c.dModel,
    f = width(c);
  return {
    attention: 4 * d * d + (c.bias ? 4 * d : 0),
    mlp: 2 * f * d + (c.bias ? f + d : 0),
    norm: 4 * d,
  };
}
export function countParams(c: GptConfig): ParamBreakdown {
  const d = c.dModel;
  const { attention, mlp, norm } = blockParams(c);
  const wte = c.vocabSize * d,
    wpe = c.contextLength * d;
  const blockEach = norm + attention + mlp;
  const blocks = c.numLayers * blockEach,
    lnF = 2 * d,
    lmHead = c.tieWeights ? 0 : wte;
  return {
    wte,
    wpe,
    blockEach,
    blocks,
    lnF,
    lmHead,
    total: wte + wpe + blocks + lnF + lmHead,
  };
}
export interface ShapeRow {
  name: string;
  shape: number[];
}
export function gptShapeTrace(
  c: Dimensions & { batch: number; seqLen: number },
): ShapeRow[] {
  const { batch: b, seqLen: t, dModel: d, numHeads: h } = c,
    f = width(c);
  positive(b, t);
  if (t > c.contextLength) throw new RangeError("系列長が文脈長を超えています");
  const rows: ShapeRow[] = [];
  function push(name: string, ...shape: number[]) {
    rows.push({ name, shape });
  }
  push("tokens", b, t);
  push("tok_emb", b, t, d);
  push("pos_emb", t, d);
  push("x0", b, t, d);
  for (let l = 0; l < c.numLayers; l++) {
    const prefix = "block" + l + ".";
    push(prefix + "ln1", b, t, d);
    for (const name of ["q", "k", "v"]) push(prefix + name, b, h, t, d / h);
    push(prefix + "scores", b, h, t, t);
    push(prefix + "context", b, h, t, d / h);
    for (const name of ["attn_out", "resid1", "ln2"])
      push(prefix + name, b, t, d);
    push(prefix + "mlp_hidden", b, t, f);
    push(prefix + "mlp_out", b, t, d);
    push(prefix + "resid2", b, t, d);
  }
  push("ln_f", b, t, d);
  push("logits", b, t, c.vocabSize);
  return rows;
}
