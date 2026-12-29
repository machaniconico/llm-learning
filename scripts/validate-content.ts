import { moduleManifestSchema } from "../src/domain/curriculum/manifest";
import { z } from "zod";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import katex from "katex";
import { full, read, ids, json, modules, root } from "./validate-dag";
import { parseCatalogJson } from "../src/domain/models/schema";
try {
  parseCatalogJson(read("models/catalog.json"), ids);
} catch (error) {
  throw Error("models/catalog.json", { cause: error });
}
const s = z.string().trim().min(1),
  en = s.regex(/[A-Za-z]/),
  moduleId = s.refine((id) => ids.has(id)),
  schemaVersion = z.literal(1);
const unique = (rows: { id: string }[]) =>
  new Set(rows.map((row) => row.id)).size === rows.length;
const figures = z
  .object({
    schemaVersion,
    figures: z
      .object({
        id: s,
        file: s.regex(/^figures\/[\w.-]+\.(png|webp|avif|jpe?g)$/),
        kind: z.literal("conceptual"),
        model: s,
        prompt: s,
        alt: s.regex(/[ぁ-んァ-ン一-龯]/),
        sha256: s.regex(/^[a-f0-9]{64}$/),
      })
      .array()
      .nonempty()
      .refine(unique),
  })
  .parse(json("figures/generated"));
for (const f of figures.figures) {
  const base = new URL("https://machaniconico.github.io/llm-learning/");
  if (
    !new URL(f.file, base).href.startsWith(base.href) ||
    createHash("sha256")
      .update(readFileSync(resolve(root, "public", f.file)))
      .digest("hex") !== f.sha256
  )
    throw Error(f.file);
}
z.object({
  schemaVersion,
  terms: z
    .object({ id: s, ja: s, en, definedIn: moduleId })
    .array()
    .nonempty()
    .refine(unique),
}).parse(json("glossary/terms"));
const notationSchema = z.object({
  schemaVersion,
  symbols: z
    .object({
      id: s,
      name: s,
      nameEn: en,
      shape: s,
      definition: s,
      latex: s,
      firstDefinedIn: moduleId,
    })
    .array()
    .nonempty()
    .refine(unique),
});
const notation = notationSchema.parse(json("glossary/notation"));
if (full) {
  const extra = notationSchema.parse(json("glossary/notation-1b"));
  notation.symbols.push(...extra.symbols);
  if (
    !unique(notation.symbols) ||
    extra.symbols.some((t) => t.firstDefinedIn === "M3-ATTN")
  )
    throw Error("記号の所属または重複");
}
for (const symbol of notation.symbols)
  katex.renderToString(symbol.latex, { throwOnError: true });
for (const { content, data } of modules) {
  moduleManifestSchema.parse(data);
  for (const m of content.matchAll(/(\$\$?)([\s\S]*?)\1/g))
    katex.renderToString(m[2]!, { throwOnError: true });
  for (const m of content.matchAll(/data-notation-id="([^"]+)"/g))
    if (!notation.symbols.some((s) => s.id === m[1]))
      throw Error("未登録の記号 " + m[1]);
  if (/\u2014/.test(content)) throw Error(data.slug);
  z.object({
    id: s,
    starterCode: s,
    referenceSolution: s,
    hiddenTests: s,
    mutants: z
      .object({ id: s, code: s, description: s })
      .array()
      .min(5)
      .refine(unique),
  }).parse(json("exercises/" + data.ladder.implement.exerciseId));
  z.object({
    id: s,
    items: z
      .object({
        id: s,
        prompt: s,
        explanation: s,
        correctChoiceId: s,
        choices: z.object({ id: s, text: s }).array().min(2).refine(unique),
      })
      .refine((i) => i.choices.some((c) => c.id === i.correctChoiceId))
      .array()
      .min(5)
      .refine(unique),
  }).parse(json("quizzes/" + data.slug));
}

import { validateMdx } from "./validate-mdx";
validateMdx(root);

import { termUses } from "./validate-dag";
import { checkFirstUse } from "./validate-terms";
checkFirstUse(termUses);

import { course } from "../src/domain/curriculum/course";
import { DIAGNOSTIC_ITEM_COUNTS } from "../src/domain/curriculum/diagnostic-router";
import {
  trainingFlops,
  gpuHours,
  attentionScoreMatrixBytes,
  kvCacheBytes,
} from "../src/numerics/cost-models";
import { fermiReference } from "../src/numerics/fermi";
import matter from "gray-matter";
if (full) {
  if (modules.length !== course.length) throw Error("教材は8件必要です");
  const keys = new Set<string>();
  for (const m of course) {
    const { data, content } = matter(read("modules/" + m.slug + ".mdx"));
    const lesson = moduleManifestSchema.parse(data);
    const l = lesson.ladder;
    if (
      lesson.id !== m.id ||
      lesson.slug !== m.slug ||
      lesson.tier !== "A" ||
      lesson.phase !== m.phase ||
      l.implement.exerciseId !== m.slug ||
      l.estimate.toleranceLog10 !== 0.18 ||
      [...lesson.prerequisites].sort().join() !==
        [...m.prerequisites].sort().join()
    )
      throw Error("教材の設定 " + m.slug);
    if (
      !figures.figures.some(
        (f) => f.id === (m.number === 3 ? "lookup" : m.slug + "-vignette"),
      )
    )
      throw Error("概念図の不足 " + m.slug);
    if (
      !content
        .split('id="stage-derive"')[1]
        ?.split('id="stage-lab"')[0]
        ?.includes("$$")
    )
      throw Error("math 導出式の不足 " + m.slug);
    const key = z
      .object({
        id: z.literal(m.slug),
        derive: z.object({ blanks: s.array().length(l.derive.itemIds.length) }),
        debug: z.object({
          cases: z.array(z.object({ id: s, correctOptionId: s })),
        }),
        estimate: z.object({
          drills: z.array(
            z.object({
              id: s,
              expected: z.number().positive().finite(),
              unit: s,
            }),
          ),
        }),
      })
      .parse(json("ladder/" + m.slug));
    if (
      !unique(key.debug.cases) ||
      key.debug.cases.map((c) => c.id).join() !== l.debug.caseIds.join() ||
      key.estimate.drills.map((d) => d.id).join() !== l.estimate.drillIds.join()
    )
      throw Error("課題の参照 " + m.slug);
    z.object({
      id: z.literal(m.slug),
      tier: z.literal("A"),
      entryPoints: s.array().nonempty(),
      mutants: z.array(z.object({ description: s })),
    }).parse(json("exercises/" + m.slug));
    const q = z
      .object({ id: z.literal(m.slug), items: z.array(z.object({ id: s })) })
      .parse(json("quizzes/" + m.slug));
    for (const { id } of q.items) {
      if (keys.has(id)) throw Error("設問の重複 " + id);
      keys.add(id);
    }
  }
  const cap = matter(read("modules/mini-capstone.mdx")).content;
  for (const m of cap.matchAll(/(\$\$?)([\s\S]*?)\1/g))
    katex.renderToString(m[2]!, { throwOnError: true });
  if (!figures.figures.some((f) => f.id === "mini-capstone-vignette"))
    throw Error("最終課題の図がありません");
  const { questions } = z
    .object({
      questions: z
        .array(
          z
            .object({
              id: s,
              moduleId,
              prompt: s,
              choices: s.array().min(2),
              correctIndex: z.number().int().nonnegative(),
            })
            .refine(
              (q) =>
                q.correctIndex < q.choices.length &&
                new Set(q.choices).size === q.choices.length,
            ),
        )
        .length(30)
        .refine(unique),
    })
    .parse(json("quizzes/diagnostic-30q"));
  for (const m of course)
    if (
      questions.filter((q) => q.moduleId === m.id).length !==
      DIAGNOSTIC_ITEM_COUNTS[m.id]
    )
      throw Error("診断テストの配分 " + m.id);
  const num = z.number().positive().finite();
  const { templates } = z
    .object({
      schemaVersion,
      templates: z
        .array(
          z.object({
            id: s,
            moduleId: z.literal("M7-SCALE"),
            kind: s,
            title: s,
            prompt: s,
            params: z.record(z.unknown()),
            unit: s,
            assumptions: s
              .regex(/[ぁ-んァ-ン一-龯]/)
              .array()
              .min(1),
            answer: num,
          }),
        )
        .min(30)
        .refine(unique),
    })
    .parse(json("estimates/fermi-templates"));
  const scenarios = new Set<string>();
  for (const t of templates) {
    const p = t.params;
    const placeholders = [...t.prompt.matchAll(/\{(\w+)\}/g)];
    if (
      !placeholders.length ||
      placeholders.some((m) => !num.safeParse(p[m[1]!]).success)
    )
      throw Error("設問の変数 " + t.id);
    let value: number;
    switch (t.kind) {
      case "train-flops":
        value = trainingFlops(num.parse(p.params), num.parse(p.tokens));
        break;
      case "gpu-hours":
        value = gpuHours(
          trainingFlops(num.parse(p.params), num.parse(p.tokens)),
          num.parse(p.peakFlops),
          num.parse(p.utilization),
        );
        break;
      case "weight-bytes":
        value = fermiReference({
          kind: t.kind,
          id: t.id,
          titleJa: t.title,
          unit: t.unit,
          assumptions: t.assumptions,
          params: {
            n: num.parse(p.params),
            bytesPerParam: num.parse(p.bytesPerParam),
          },
        });
        break;
      case "score-matrix-bytes":
        value = attentionScoreMatrixBytes(
          z
            .object({
              batch: num,
              heads: num,
              seqLen: num,
              bytesPerElement: num,
            })
            .parse(p),
        );
        break;
      case "kv-cache-bytes":
        value = kvCacheBytes(
          z
            .object({
              variant: z.enum(["mha", "mqa", "gqa", "mla"]),
              layers: num,
              dModel: num,
              numHeads: num,
              headDim: num,
              numKvHeads: num.optional(),
              latentDim: num.optional(),
              ropeDim: num.optional(),
              bytesPerElement: num,
            })
            .parse(p.config),
          z.object({ batch: num, seqLen: num }).parse(p),
        );
        break;
      default:
        throw Error("未登録の種類 " + t.kind);
    }
    const id = t.kind + JSON.stringify(p);
    if (
      scenarios.has(id) ||
      !Number.isFinite(value) ||
      Math.abs(value - t.answer) > 1e-9 * value
    )
      throw Error("概算問題の参照値 " + t.id);
    scenarios.add(id);
  }
}
