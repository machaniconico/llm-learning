import { readdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import matter from "gray-matter";
import math from "remark-math";
import { z } from "zod";
import { calculateExample } from "../src/numerics/examples";

// Resolve Astro's own parser so that quoted attributes, fenced examples and
// Markdown image references follow the same grammar as the lesson build.
type Node = {
  type: string;
  lang?: string;
  name?: string;
  value?: string;
  position?: {
    start: { line: number; offset: number };
    end: { offset: number };
  };
  attributes?: { name?: string; value?: string | { value: string } }[];
  children?: Node[];
};
const fromAstro = createRequire(import.meta.resolve("@astrojs/mdx"));
const mdx = await import(pathToFileURL(fromAstro.resolve("@mdx-js/mdx")).href);
const parser: { parse: (source: string) => Node } = mdx.createProcessor({
  remarkPlugins: [math],
});

function matches(expected: unknown, received: unknown): boolean {
  if (typeof expected === "number") {
    return (
      typeof received === "number" &&
      Number.isFinite(received) &&
      Math.abs(received - expected) <= 1e-9 * Math.max(1, Math.abs(expected))
    );
  }
  if (
    !expected ||
    !received ||
    typeof expected !== "object" ||
    typeof received !== "object" ||
    Array.isArray(received) !== Array.isArray(expected)
  )
    return false;
  const entries = Object.entries(received);
  return (
    entries.length === Object.keys(expected).length &&
    Object.entries(expected).every(
      ([key, value], i) =>
        entries[i]![0] === key && matches(value, entries[i]![1]),
    )
  );
}

const ja = z
  .string()
  .trim()
  .regex(/[ぁ-んァ-ヶ一-龯]/);
const explanation = z
  .object({
    kind: z.string(),
    inputs: z.string(),
    result: z.string(),
    purpose: ja.min(12),
    steps: ja.transform((s) => s.split("|")).pipe(ja.min(8).array().min(2)),
    example: ja,
  })
  .strict();

function checkExample(node: Node) {
  const props = Object.fromEntries(
    (node.attributes ?? []).map((a) => [a.name, a.value]),
  );
  const { kind, inputs, result, example } = explanation.parse(props);
  const expected = calculateExample(kind, JSON.parse(inputs));
  if (!matches(expected, JSON.parse(result)))
    throw Error(kind + " の計算結果が一致しません");
  const outputs = Object.values(expected).flat(Infinity);
  if (example.split("@").length !== outputs.length + 1)
    throw Error("計算例の出力数が違います");
}

function viaBase(node: Node) {
  if (
    node.attributes?.some((a) => !a.name || a.name.toLowerCase() === "srcset")
  )
    return false;
  const src = node.attributes?.filter((a) => a.name?.toLowerCase() === "src");
  if (src?.length !== 1 || typeof src[0]?.value !== "object" || !src[0].value)
    return false;
  const expression = src[0].value.value.trim();
  if (expression.includes("..")) return false;
  return (
    /^pathFor\(\s*(?:art\.figures\[\d+\]\.file|["']figures\/[\w.-]+["'])\s*\)$/.test(
      expression,
    ) ||
    /^import\.meta\.env\.BASE_URL\s*\+\s*["']\/?figures\/[\w.-]+["']$/.test(
      expression,
    ) ||
    /^\x60\$\{import\.meta\.env\.BASE_URL\}\/?figures\/[\w.-]+\x60$/.test(
      expression,
    )
  );
}

const svgLinks = ["href", "xlink:href", "xlinkhref"];
const figureAttributes = new Map([
  ["image", svgLinks],
  ["feimage", svgLinks],
  ["use", svgLinks],
  ["source", ["src", "srcset"]],
  ["object", ["data"]],
  ["embed", ["src"]],
  ["video", ["poster"]],
  ["input", ["src"]],
]);

const cssImage = /\b(?:url|(?:-webkit-)?image-set|image)\s*\(/i;
const displayClass =
  /(?:^|[^\w-])(?:math-display|language-math|katex-display)(?![\w-])/;

function checkRaw(node: Node, where: string, source: string) {
  const tag = node.name?.toLowerCase();
  const refs = tag && figureAttributes.get(tag);
  const figureError =
    where + " 図版の参照には BASE_URL 経由の pathFor を使ってください";
  if (
    tag === "style" &&
    node.position &&
    cssImage.test(
      source.slice(node.position.start.offset, node.position.end.offset),
    )
  )
    throw Error(figureError);
  for (const { name, value } of node.attributes ?? []) {
    const key = name?.toLowerCase();
    const text = typeof value === "string" ? value : (value?.value ?? "");
    // Treat each URL as a single src, including both alternatives on a source.
    if (
      refs &&
      (!key ||
        (refs.includes(key) &&
          !viaBase({ type: node.type, attributes: [{ name: "src", value }] })))
    )
      throw Error(figureError);
    if ((!key || key === "style") && cssImage.test(text))
      throw Error(figureError);
    if (
      (!key ||
        key === "class" ||
        key === "classname" ||
        key === "class:list") &&
      displayClass.test(text)
    )
      throw Error(
        where + " math 表示数式には $$ と MathExplain を使ってください",
      );
  }
}

// JSX inside an MDX expression lives in the parser's ESTree, outside children.
// Use its original source ranges so viaBase sees the exact expression.
type Range = { start: number; end: number };
type JsxElement = Range & {
  loc: { start: { line: number } };
  openingElement: {
    name: Range;
    attributes: (Range & {
      name?: Range;
      value?: Range & { type: string; value?: string };
    })[];
  };
};

function checkExpression(expression: unknown, source: string, file: string) {
  if (expression && typeof expression === "object") {
    if ("type" in expression && expression.type === "JSXElement") {
      const element = expression as typeof expression & JsxElement;
      const opening = element.openingElement;
      const line = element.loc.start.line;
      const where = file + ":" + line;
      const node = {
        type: expression.type,
        name: source.slice(opening.name.start, opening.name.end),
        position: {
          start: { line, offset: element.start },
          end: { offset: element.end },
        },
        attributes: opening.attributes.map(({ name, value, start, end }) => ({
          name: name && source.slice(name.start, name.end),
          value: !name
            ? source.slice(start, end)
            : value?.type === "JSXExpressionContainer"
              ? { value: source.slice(value.start + 1, value.end - 1) }
              : value?.value,
        })),
      };
      if (node.name.toLowerCase() === "img" && !viaBase(node))
        throw Error(where + " 図版の参照には BASE_URL が必要です");
      checkRaw(node, where, source);
    }
    for (const child of Object.values(expression))
      checkExpression(child, source, file);
  }
}

function inspect(source: string, file: string) {
  let tree: Node;
  try {
    tree = parser.parse(source);
  } catch (error) {
    throw Error(file + " (BASE_URL / math) MDX 構文エラー", { cause: error });
  }
  const ids = new Set<string>();
  function visit(node: Node, inBlock = false) {
    const where = file + ":" + (node.position?.start.line ?? 1);
    if (
      node.type === "image" ||
      node.type === "imageReference" ||
      (node.name?.toLowerCase() === "img" && !viaBase(node))
    )
      throw Error(
        where + " 図版の参照には BASE_URL 経由の pathFor を使ってください",
      );
    if (node.type === "code" && node.lang === "math")
      throw Error(
        where + " math フェンスの代わりに $$ と MathExplain を使ってください",
      );
    checkRaw(node, where, source);
    for (const part of [
      node,
      ...(node.attributes ?? []),
      ...(node.attributes ?? []).map((a) => a.value),
    ]) {
      if (part && typeof part === "object" && "data" in part)
        checkExpression(part.data, source, file);
    }
    const attr = (key: string) =>
      node.attributes?.find((a) => a.name === key)?.value;
    const block = attr("data-testid") === "math-block";
    if (block) {
      const id = attr("data-math-id");
      if (
        typeof id !== "string" ||
        !id.trim() ||
        ids.has(id) ||
        node.children?.filter((n) => n.type === "math").length !== 1 ||
        node.children?.filter((n) => n.name === "MathExplain").length !== 1
      )
        throw Error(where + " math 数式と解説を一対一で配置してください");
      ids.add(id);
    }
    if ((node.type === "math" || node.name === "MathExplain") && !inBlock)
      throw Error(where + " math 数式または解説が単独です");
    if (
      node.type === "inlineMath" &&
      source.startsWith("$$", node.position?.start.offset)
    )
      throw Error(where + " math 表示数式は独立した行に置いてください");
    if (node.name === "MathExplain") {
      try {
        checkExample(node);
      } catch (error) {
        throw Error(where + " math 計算例を確認してください", { cause: error });
      }
    }
    node.children?.forEach((child) => visit(child, block));
  }
  visit(tree);
  if (file.endsWith("m3-attention.mdx") && ids.size < 3)
    throw Error(file + " math 表示数式が不足しています");
}

export function validateMdx(root: string) {
  const dir = resolve(root, "src/content");
  for (const name of readdirSync(dir, { recursive: true, encoding: "utf8" })) {
    if (!name.endsWith(".mdx")) continue;
    const text = readFileSync(resolve(dir, name), "utf8");
    const { content } = matter(text);
    // Retain original line numbers in diagnostics without parsing YAML as MDX.
    const offset =
      text.slice(0, text.length - content.length).split("\n").length - 1;
    inspect("\n".repeat(offset) + content, name);
  }
}
