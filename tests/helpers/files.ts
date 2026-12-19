import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { rootPath } from "./paths";

const SKIPPED_DIRS = new Set([
  "node_modules",
  "dist",
  ".astro",
  ".git",
  "test-results",
  "playwright-report",
]);

export function listFiles(
  relativeDir: string,
  extensions?: readonly string[],
): string[] {
  const start = rootPath(relativeDir);
  if (!existsSync(start)) {
    return [];
  }
  const found: string[] = [];
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (SKIPPED_DIRS.has(entry.name)) {
        continue;
      }
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (
        !extensions ||
        extensions.some((ext) => entry.name.endsWith(ext))
      ) {
        found.push(full);
      }
    }
  };
  if (statSync(start).isDirectory()) {
    walk(start);
  }
  return found.sort();
}

export function readText(absolutePath: string): string {
  return readFileSync(absolutePath, "utf8");
}

export function readRootText(...parts: string[]): string {
  return readFileSync(rootPath(...parts), "utf8");
}

export function readRootJson<T>(...parts: string[]): T {
  return JSON.parse(readRootText(...parts)) as T;
}

export function relativeToRoot(absolutePath: string): string {
  return path.relative(rootPath(), absolutePath);
}

/** Removes block and line comments so scans only see executable text. */
export function stripComments(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:])\/\/.*$/gm, "$1");
}
