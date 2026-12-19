import { moduleManifestSchema } from "../src/domain/curriculum/manifest";
import { z } from "zod";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import katex from "katex";
import { ids, json, modules, root } from "./validate-dag";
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
const notation = z
  .object({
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
  })
  .parse(json("glossary/notation"));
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
