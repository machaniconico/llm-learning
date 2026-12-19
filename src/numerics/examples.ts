import { lessonValue } from "./lesson-math";
import { z } from "zod";
import { matrixFromRows, matrixToRows, matmul, transpose } from "./matrix";
import { scaledDotProductAttention } from "./attention";
import { softmax } from "./softmax";
import { applyRope } from "./rope";
import {
  attentionScoreMatrixBytes,
  kvCacheBytes,
  attentionWeightParams,
} from "./cost-models";

const scalar = z
  .number()
  .finite()
  .min(-1e4)
  .max(1e4)
  .refine((x) => Number(x.toPrecision(4)) === x);
const count = z.number().int().min(1).max(1e4);
const vector = scalar.array().min(1);
const matrix = vector.array().min(1).transform(matrixFromRows);
const config = z
  .object({
    variant: z.enum(["mha", "mqa", "gqa", "mla"]),
    layers: count,
    dModel: count,
    numHeads: count,
    headDim: count,
    numKvHeads: count.optional(),
    latentDim: count.optional(),
    ropeDim: count.optional(),
    bytesPerElement: count,
  })
  .strict();

export function calculateExample(kind: string, inputs: unknown) {
  switch (kind) {
    case "dot-product": {
      const { q, k } = z
        .object({ q: vector, k: vector })
        .strict()
        .parse(inputs);
      return {
        score: matmul(matrixFromRows([q]), transpose(matrixFromRows([k])))
          .data[0]!,
      };
    }
    case "scale": {
      const { score, dK } = z
        .object({ score: scalar, dK: count })
        .strict()
        .parse(inputs);
      return { scaled: score / Math.sqrt(dK) };
    }
    case "dot-variance": {
      const { dK } = z.object({ dK: count }).strict().parse(inputs);
      return { variance: dK, scaledVariance: dK / Math.sqrt(dK) ** 2 };
    }
    case "softmax": {
      const { scores } = z.object({ scores: vector }).strict().parse(inputs);
      return { weights: Array.from(softmax(scores)) };
    }
    case "attention": {
      const { q, k, v, causal } = z
        .object({
          q: matrix,
          k: matrix,
          v: matrix,
          causal: z.boolean().optional(),
        })
        .strict()
        .parse(inputs);
      const { weights, output } = scaledDotProductAttention(q, k, v, {
        causal,
      });
      return { weights: matrixToRows(weights), output: matrixToRows(output) };
    }
    case "matmul": {
      const { a, b } = z
        .object({ a: matrix, b: matrix })
        .strict()
        .parse(inputs);
      return { product: matrixToRows(matmul(a, b)) };
    }
    case "rope": {
      const { x, m, pairIndex, headDim, base } = z
        .object({
          x: z.tuple([scalar, scalar]),
          m: scalar,
          pairIndex: z.number().int().nonnegative(),
          headDim: count.multipleOf(2),
          base: count.optional(),
        })
        .strict()
        .parse(inputs);
      if (pairIndex >= headDim / 2) throw Error("回転するペアが範囲外です");
      const row = new Float64Array(headDim);
      row.set(x, 2 * pairIndex);
      const { data } = applyRope(matrixFromRows([Array.from(row)]), [m], base);
      return {
        rotated: Array.from(data.slice(2 * pairIndex, 2 * pairIndex + 2)),
      };
    }
    case "score-matrix-bytes":
      return {
        bytes: attentionScoreMatrixBytes(
          z
            .object({
              batch: count,
              heads: count,
              seqLen: count,
              bytesPerElement: count,
            })
            .strict()
            .parse(inputs),
        ),
      };
    case "kv-cache-bytes": {
      const {
        config: c,
        batch,
        seqLen,
      } = z
        .object({ config, batch: count, seqLen: count })
        .strict()
        .parse(inputs);
      return { bytes: kvCacheBytes(c, { batch, seqLen }) };
    }
    case "weight-params":
      return {
        params: attentionWeightParams(
          z.object({ config }).strict().parse(inputs).config,
        ),
      };
    default:
      return { value: lessonValue(kind, inputs) };
  }
}
