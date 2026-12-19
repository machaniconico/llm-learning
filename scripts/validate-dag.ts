import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import matter from "gray-matter";
import { moduleManifestSchema } from "../src/domain/curriculum/manifest";
import { validateDag } from "../src/domain/curriculum/dag";
const pos = process.argv.indexOf("--root");
export const root = resolve(pos < 0 ? "." : process.argv[pos + 1]!);
export const read = (path: string) =>
  readFileSync(resolve(root, "src/content", path), "utf8");
export const json = (path: string): unknown => JSON.parse(read(path + ".json"));
import { existsSync } from "node:fs";
import { course } from "../src/domain/curriculum/course";
import { transitivePrerequisites } from "../src/domain/curriculum/dag";
import { z } from "zod";
const files = readdirSync(resolve(root, "src/content/modules"));
export const full =
  existsSync(resolve(root, "src/content/glossary/terms-1b.json")) ||
  files.includes("mini-capstone.mdx") ||
  course.some((m) => m.number !== 3 && files.includes(m.slug + ".mdx"));
export const modules = files
  .filter((f) => f !== "mini-capstone.mdx")
  .filter((f) => f.endsWith(".mdx"))
  .map((f) => matter(read("modules/" + f)));
const nodes = modules.map((m) =>
  moduleManifestSchema.pick({ id: true, prerequisites: true }).parse(m.data),
);
const result = validateDag(nodes);
if (!result.ok || !nodes.length) throw Error(JSON.stringify(result));
export const ids = new Set(result.order);
for (const term of (
  json("glossary/terms") as { terms: { definedIn: string }[] }
).terms)
  if (!ids.has(term.definedIn))
    throw Error("未定義のモジュール " + term.definedIn);

import { checkDefinitions } from "./validate-terms";
const scope = new Set<string>();
let additions: { terms: unknown[] } = { terms: [] };
if (full) {
  const next = z
    .object({
      schemaVersion: z.literal(1),
      scope: z.array(z.string()).length(7),
      terms: z.array(
        z.object({
          id: z.string(),
          ja: z.string(),
          en: z.string(),
          definedIn: z.string(),
        }),
      ),
    })
    .parse(json("glossary/terms-1b"));
  const definitions = z
    .record(z.string())
    .parse(json("glossary/definitions-1b"));
  for (const m of course.filter((m) => m.number !== 3)) {
    if (
      !next.scope.includes(m.id) ||
      !next.terms.some((t) => t.definedIn === m.id) ||
      !transitivePrerequisites(nodes, m.id).includes("M3-ATTN")
    )
      throw Error("前提または用語の不足 " + m.id);
    scope.add(m.id);
  }
  const known = new Set(
    (json("glossary/terms") as { terms: { id: string }[] }).terms.map(
      (t) => t.id,
    ),
  );
  additions = {
    terms: next.terms.map((t) => {
      if (!scope.has(t.definedIn) || known.has(t.id))
        throw Error("用語の所属または重複 " + t.id);
      known.add(t.id);
      return { ...t, definition: definitions[t.id] };
    }),
  };
}
function scopedUses(inScope: boolean, glossary: unknown) {
  const selected = nodes.filter((n) => scope.has(n.id) === inScope);
  const bodies = modules.filter((_, i) => scope.has(nodes[i]!.id) === inScope);
  return checkDefinitions(selected, bodies, glossary);
}
export const termUses = [
  ...scopedUses(false, json("glossary/terms")),
  ...(full ? scopedUses(true, additions) : []),
];
