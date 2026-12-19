import { execFile } from "node:child_process";
import { cpSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import matter from "gray-matter";
import { rootPath } from "./paths";
import { withTempDir } from "./python";

export interface ScriptRun {
  code: number;
  stdout: string;
  stderr: string;
}

export type ScriptName = "validate-content" | "validate-dag";

/** Copies only what the validators may read: src/content and public. */
export function copyContentTree(dir: string): string {
  const root = path.join(dir, "root");
  mkdirSync(root, { recursive: true });
  cpSync(rootPath("src", "content"), path.join(root, "src", "content"), {
    recursive: true,
  });
  cpSync(rootPath("public", "figures"), path.join(root, "public", "figures"), {
    recursive: true,
  });
  return root;
}

export function runValidator(
  script: ScriptName,
  root: string | null,
): Promise<ScriptRun> {
  const args = ["exec", "tsx", `scripts/${script}.ts`];
  if (root) {
    args.push("--root", root);
  }
  return new Promise((resolve) => {
    execFile(
      "pnpm",
      args,
      { cwd: rootPath(), timeout: 180_000, maxBuffer: 64 * 1024 * 1024 },
      (error, stdout, stderr) => {
        const code = error && typeof error.code === "number" ? error.code : 0;
        resolve({
          code: error && typeof error.code !== "number" ? 1 : code,
          stdout,
          stderr,
        });
      },
    );
  });
}

export function withContentTree<T>(
  fn: (root: string) => Promise<T>,
): Promise<T> {
  return withTempDir(async (dir) => fn(copyContentTree(dir)));
}

export function editJson(
  file: string,
  edit: (data: Record<string, unknown>) => void,
): void {
  const data = JSON.parse(readFileSync(file, "utf8")) as Record<
    string,
    unknown
  >;
  edit(data);
  writeFileSync(file, `${JSON.stringify(data, null, 2)}\n`, "utf8");
}

export function editMdxFrontmatter(
  file: string,
  edit: (data: Record<string, unknown>, content: string) => string | void,
): void {
  const parsed = matter(readFileSync(file, "utf8"));
  const data = parsed.data as Record<string, unknown>;
  const content = edit(data, parsed.content) ?? parsed.content;
  writeFileSync(file, matter.stringify(content, data), "utf8");
}

export function writeAdditionalModule(
  root: string,
  id: string,
  slug: string,
  prerequisites: string[],
): void {
  const source = path.join(root, "src", "content", "modules", "m3-attention.mdx");
  const parsed = matter(readFileSync(source, "utf8"));
  const data = { ...(parsed.data as Record<string, unknown>) };
  data.id = id;
  data.slug = slug;
  data.prerequisites = prerequisites;
  writeFileSync(
    path.join(root, "src", "content", "modules", `${slug}.mdx`),
    matter.stringify(parsed.content, data),
    "utf8",
  );
}
