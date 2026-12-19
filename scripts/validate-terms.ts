import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { z } from "zod";
import math from "remark-math";
import {
  transitivePrerequisites,
  type DagNode,
} from "../src/domain/curriculum/dag";

// Use the same Markdown grammar as the lesson. Code, imports, comments, URLs
// and frontmatter cannot establish a definition or trigger first use.
const fromAstro = createRequire(import.meta.resolve("@astrojs/mdx"));
const mdx = await import(pathToFileURL(fromAstro.resolve("@mdx-js/mdx")).href);
const parser = mdx.createProcessor({ remarkPlugins: [math] });
type Node = {
  type: string;
  name?: string;
  value?: string;
  children?: Node[];
  attributes?: { name?: string; value?: unknown }[];
};
function prose(node: Node): string {
  if (node.type === "text" || node.type === "inlineCode")
    return node.value ?? "";
  if (node.name === "MathExplain")
    return (node.attributes ?? [])
      .filter(
        (a) =>
          ["purpose", "steps", "example"].includes(a.name ?? "") &&
          typeof a.value === "string",
      )
      .map((a) => a.value)
      .join("\n");
  return (node.children ?? [])
    .map(prose)
    .join(
      ["paragraph", "strong", "emphasis", "heading"].includes(node.type)
        ? ""
        : "\n",
    );
}
const text = z.string().trim().min(1);
const entry = z.object({
  id: text,
  ja: text,
  en: text.regex(/[A-Za-z]/),
  definedIn: text,
  alias: text.optional(),
  definition: text.min(8).regex(/[ぁ-んァ-ヶ一-龯]/),
});
type Term = z.infer<typeof entry>;
function label(term: Term) {
  return (
    term.ja + "（" + term.en + (term.alias ? "、" + term.alias : "") + "）"
  );
}
function occurs(body: string, name: string) {
  return new RegExp(
    "\\b" + name.replace(/[.*+?^$()|[\]\\]/g, "\\$&") + "\\b",
    "i",
  ).test(body);
}
export function checkDefinitions(
  nodes: DagNode[],
  modules: { content: string }[],
  glossary: unknown,
) {
  const terms = z
    .object({ terms: entry.array().nonempty() })
    .parse(glossary).terms;
  const uses: { id: string; body: string; term: Term }[] = [];
  const labels = new Set(terms.map(label));
  const lessons = nodes.map(({ id }, index) => {
    let body: string;
    try {
      body = prose(parser.parse(modules[index]!.content));
    } catch (error) {
      throw Error(id + " MDX の構文を確認してください (math / BASE_URL)", {
        cause: error,
      });
    }
    const allowed = new Set([id, ...transitivePrerequisites(nodes, id)]);
    return { id, body, allowed };
  });
  for (const term of terms) {
    for (const { id, body, allowed } of lessons) {
      const used =
        body.includes(term.ja) ||
        occurs(body, term.en) ||
        (term.alias && occurs(body, term.alias));
      if (
        term.definedIn === id &&
        !body.includes(label(term) + "は、" + term.definition)
      )
        throw Error(id + " 本文に用語の定義がありません " + label(term));
      if (!used) continue;
      if (!allowed.has(term.definedIn))
        throw Error(id + " より先に定義が必要です " + term.ja);
      uses.push({ id, body, term });
    }
  }
  // A bilingual definition must not vanish from coverage by losing its row.
  for (const { id, body } of lessons) {
    for (const m of body.matchAll(/（[A-Za-z][^）\n]*）は、/g)) {
      const before = body.slice(0, m.index! + m[0].length - 2);
      if (![...labels].some((l) => before.endsWith(l)))
        throw Error(id + " 用語集に定義がありません " + m[0]);
    }
  }
  return uses;
}
export function checkFirstUse(uses: ReturnType<typeof checkDefinitions>) {
  for (const { id, body, term } of uses) {
    const start = body.indexOf(term.ja);
    const previous = body.slice(0, start);
    if (
      start < 0 ||
      !body.startsWith(label(term), start) ||
      occurs(previous, term.en) ||
      (term.alias && occurs(previous, term.alias))
    )
      throw Error(
        id + " 用語の初出には英語と略称を併記してください " + label(term),
      );
  }
}
