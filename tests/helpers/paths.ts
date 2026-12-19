import path from "node:path";

export const ROOT = process.cwd();

export function rootPath(...parts: string[]): string {
  return path.join(ROOT, ...parts);
}
