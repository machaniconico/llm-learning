import { z } from "zod";
import { reuse } from "./autograd";
import { trainBpe, encode } from "./bpe";
import { clipGlobalNorm, learningRate } from "./optimizer";
import { probabilities, kvCacheOpCounts } from "./sampling";
import { trainingFlops, gpuHours } from "./cost-models";
import { standardError } from "./stats";
const n = z.number().finite();
const positive = n.positive(),
  count = positive.int();
export function lessonValue(kind: string, input: unknown): number {
  switch (kind) {
    case "reuse-value":
    case "reuse-gradient": {
      const { a } = z.object({ a: n }).strict().parse(input);
      return kind === "reuse-value" ? reuse(a).value : reuse(a).grad;
    }
    case "central": {
      const { a, h } = z.object({ a: n, h: positive }).strict().parse(input);
      return (reuse(a + h).value - reuse(a - h).value) / (2 * h);
    }
    case "vocabulary":
    case "compression": {
      const { text, merges } = z
        .object({
          text: z.string().min(1).max(100),
          merges: n.int().min(0).max(100),
        })
        .strict()
        .parse(input);
      const pairs = trainBpe(text, merges);
      return kind === "vocabulary"
        ? 256 + pairs.length
        : new TextEncoder().encode(text).length / encode(text, pairs).length;
    }
    case "embedding": {
      const { v, d } = z.object({ v: count, d: count }).strict().parse(input);
      return v * d;
    }
    case "split": {
      const { d, h } = z.object({ d: count, h: count }).strict().parse(input);
      if (d % h) throw Error("分割できません");
      return d / h;
    }
    case "residual": {
      const { x, f } = z.object({ x: n, f: n }).strict().parse(input);
      return x + f;
    }
    case "surprise": {
      const { p } = z
        .object({ p: positive.max(1) })
        .strict()
        .parse(input);
      return -Math.log(p);
    }
    case "clip":
    case "norm": {
      const { g, max } = z
        .object({ g: n.array().min(1), max: positive })
        .strict()
        .parse(input);
      const clipped = clipGlobalNorm([Float64Array.from(g)], max);
      return kind === "clip" ? clipped.grads[0]![0]! : clipped.norm;
    }
    case "warmup": {
      const { t, peak, w } = z
        .object({ t: n.int().nonnegative(), peak: positive, w: count })
        .strict()
        .parse(input);
      if (t > w) throw Error("ウォームアップ範囲外");
      return learningRate(t, {
        peakLr: peak,
        warmupSteps: w,
        totalSteps: w + 1,
      });
    }
    case "temperature": {
      const { scores, t } = z
        .object({ scores: n.array().min(1), t: positive })
        .strict()
        .parse(input);
      return probabilities(scores, t, 0, 1)[0]!;
    }
    case "positions":
    case "cached": {
      const { t } = z.object({ t: count }).strict().parse(input);
      const counts = kvCacheOpCounts(t);
      return kind === "positions" ? counts.withoutCache : counts.withCache;
    }
    case "flops": {
      const { n, d } = z.object({ n: count, d: count }).strict().parse(input);
      return trainingFlops(n, d);
    }
    case "gpu-time": {
      const { work, speed, u } = z
        .object({ work: positive, speed: positive, u: positive.max(1) })
        .strict()
        .parse(input);
      return gpuHours(work, speed, u);
    }
    case "parallel": {
      const { hours, gpus } = z
        .object({ hours: positive, gpus: count })
        .strict()
        .parse(input);
      return hours / gpus;
    }
    case "rate": {
      const { k, n } = z
        .object({ k: z.number().int().nonnegative(), n: count })
        .strict()
        .parse(input);
      if (k > n) throw Error("正答数の超過");
      return k / n;
    }
    case "se":
    case "margin": {
      const { p, n } = z
        .object({ p: z.number().min(0).max(1), n: count })
        .strict()
        .parse(input);
      return standardError(p, n) * (kind === "se" ? 1 : 1.96);
    }
    case "factor": {
      const { e, m } = z
        .object({ e: positive, m: positive })
        .strict()
        .parse(input);
      return Math.max(e / m, m / e);
    }
    default:
      throw Error("未登録の計算例 " + kind);
  }
}
