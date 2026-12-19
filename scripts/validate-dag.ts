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
export const modules = readdirSync(resolve(root, "src/content/modules"))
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
export const termUses = checkDefinitions(
  nodes,
  modules,
  json("glossary/terms"),
);
