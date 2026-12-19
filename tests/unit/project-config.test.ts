import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { promisify } from "node:util";
import { describe, expect, it } from "vitest";
import {
  listFiles,
  readRootJson,
  readRootText,
  readText,
} from "../helpers/files";
import { rootPath } from "../helpers/paths";

const run = promisify(execFile);

interface PackageJson {
  type?: string;
  packageManager?: string;
  scripts?: Record<string, string>;
  dependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
}

function pkg(): PackageJson {
  return readRootJson<PackageJson>("package.json");
}

function allDeps(): Record<string, string> {
  const p = pkg();
  return { ...p.dependencies, ...p.devDependencies };
}

describe("G1 package.json and Gate 1A scripts", () => {
  it("is an ESM pnpm project with a committed lockfile", () => {
    expect(pkg().type).toBe("module");
    expect(pkg().packageManager).toMatch(/^pnpm@/);
    expect(existsSync(rootPath("pnpm-lock.yaml"))).toBe(true);
  });

  it("defines every Gate 1A script", () => {
    const scripts = pkg().scripts ?? {};
    for (const name of [
      "dev",
      "build",
      "preview",
      "format",
      "format:check",
      "lint",
      "typecheck",
      "content:validate",
      "curriculum:validate",
      "test:unit",
      "test:numerical",
      "test:e2e",
    ]) {
      expect(scripts[name], name).toBeTruthy();
    }
  });

  it("routes each test script to the right runner and folder", () => {
    const scripts = pkg().scripts ?? {};
    expect(scripts["test:unit"]).toMatch(/vitest/);
    expect(scripts["test:unit"]).toMatch(/tests\/unit/);
    expect(scripts["test:numerical"]).toMatch(/vitest/);
    expect(scripts["test:numerical"]).toMatch(/tests\/numerical/);
    expect(scripts["test:e2e"]).toMatch(/playwright test/);
    expect(scripts["format:check"]).toMatch(/prettier/);
    expect(scripts["format:check"]).toMatch(/--check/);
    expect(scripts["content:validate"]).toMatch(/validate-content/);
    expect(scripts["curriculum:validate"]).toMatch(/validate-dag/);
    expect(scripts["typecheck"]).toMatch(/tsc|astro check/);
  });

  it("declares the required stack", () => {
    const deps = allDeps();
    for (const name of [
      "astro",
      "react",
      "react-dom",
      "@astrojs/react",
      "@astrojs/mdx",
      "remark-math",
      "rehype-katex",
      "katex",
      "tailwindcss",
      "lucide-react",
      "d3-scale",
      "d3-shape",
      "dexie",
      "nanostores",
      "zod",
      "pyodide",
      "vitest",
      "fast-check",
      "@playwright/test",
      "@axe-core/playwright",
      "fake-indexeddb",
      "gray-matter",
      "tsx",
      "prettier",
      "eslint",
      "typescript",
    ]) {
      expect(deps[name], name).toBeTruthy();
    }
    expect(Object.keys(deps).some((n) => n.startsWith("@codemirror/"))).toBe(
      true,
    );
    expect(Object.keys(deps).some((n) => n.startsWith("@radix-ui/"))).toBe(
      true,
    );
    expect(deps["astro"]).toMatch(/\^?5\./);
    expect(deps["react"]).toMatch(/\^?19\./);
  });

  it("adds no 3D, WebGL or graphics engine dependency", () => {
    const names = Object.keys(allDeps());
    const banned = /^(?:three|@react-three\/.+|babylonjs|@babylonjs\/.+|regl|gl-matrix|ogl|pixi\.js|d3-3d)$/;
    expect(names.filter((name) => banned.test(name))).toEqual([]);
  });

  it("never loads Inter through a font package", () => {
    const names = Object.keys(allDeps());
    const interPackages = names.filter((n) => /^inter$|fontsource.*\binter$/i.test(n));
    expect(interPackages).toEqual([]);
  });
});

describe("G1 TypeScript and tooling configuration", () => {
  it("enables strict mode and noUncheckedIndexedAccess", () => {
    const tsconfig = readRootJson<{
      extends?: string;
      compilerOptions?: Record<string, unknown>;
      include?: string[];
    }>("tsconfig.json");
    const strict =
      tsconfig.compilerOptions?.strict === true ||
      /astro\/tsconfigs\/(?:strict|strictest)/.test(tsconfig.extends ?? "");
    expect(strict).toBe(true);
    expect(tsconfig.compilerOptions?.noUncheckedIndexedAccess).toBe(true);
    expect(JSON.stringify(tsconfig.include ?? [])).toMatch(/tests/);
  });

  it("configures vitest for node and playwright for two browsers", () => {
    expect(readRootText("vitest.config.ts")).toMatch(/environment:\s*["']node["']/);
    const playwright = readRootText("playwright.config.ts");
    expect(playwright).toMatch(/chromium/);
    expect(playwright).toMatch(/firefox/);
    expect(playwright).toMatch(/\/llm-learning\//);
    expect(playwright).toMatch(/tests\/e2e/);
    expect(playwright).toMatch(/trace/);
    expect(playwright).toMatch(/html/);
  });

  it("uses Prettier defaults without overrides", () => {
    for (const file of [
      ".prettierrc",
      ".prettierrc.json",
      ".prettierrc.js",
      "prettier.config.js",
      "prettier.config.mjs",
    ]) {
      if (existsSync(rootPath(file))) {
        const text = readRootText(file).replace(/\s+/g, "");
        expect(["", "{}", "module.exports={};", "exportdefault{};"]).toContain(
          text,
        );
      }
    }
    expect(
      (pkg() as Record<string, unknown>)["prettier"] === undefined ||
        JSON.stringify((pkg() as Record<string, unknown>)["prettier"]) === "{}",
    ).toBe(true);
  });
});

describe("G1 GitHub Pages delivery", () => {
  it("ships .nojekyll and no public/runner copy", () => {
    expect(existsSync(rootPath("public", ".nojekyll"))).toBe(true);
    expect(existsSync(rootPath("public", "runner"))).toBe(false);
    expect(existsSync(rootPath("runner", "index.html"))).toBe(true);
    expect(existsSync(rootPath("runner", "bridge.ts"))).toBe(true);
    expect(existsSync(rootPath("runner", "python.worker.ts"))).toBe(true);
  });

  it("deploys through the official Pages actions", () => {
    const deploy = readRootText(".github", "workflows", "deploy.yml");
    for (const needle of [
      "actions/configure-pages",
      "actions/upload-pages-artifact",
      "actions/deploy-pages",
      "pages: write",
      "id-token: write",
      "pnpm build",
    ]) {
      expect(deploy, needle).toContain(needle);
    }
  });

  it("runs the full Gate 1A in CI", () => {
    const ci = readRootText(".github", "workflows", "ci.yml");
    for (const needle of [
      "pnpm install --frozen-lockfile",
      "generate-reference.py --check",
      "pnpm format:check",
      "pnpm lint",
      "pnpm typecheck",
      "pnpm content:validate",
      "pnpm curriculum:validate",
      "pnpm test:unit",
      "pnpm test:numerical",
      "pnpm build",
      "pnpm test:e2e",
      "playwright install",
      "chromium",
      "firefox",
    ]) {
      expect(ci, needle).toContain(needle);
    }
  });

  it("sets site and base in astro.config.mjs with an env override", () => {
    const text = readRootText("astro.config.mjs");
    expect(text).toContain("https://machaniconico.github.io");
    expect(text).toContain("/llm-learning");
    expect(text).toContain("PUBLIC_BASE_PATH");
    expect(text).toContain("remark-math");
    expect(text).toContain("rehype-katex");
  });

  it("resolves the default and overridden base at runtime", async () => {
    const script =
      'import c from "./astro.config.mjs"; console.log(JSON.stringify({ site: c.site, base: c.base }));';
    const read = async (env: Record<string, string | undefined>) => {
      const merged = { ...process.env, ...env };
      if (env.PUBLIC_BASE_PATH === undefined) {
        delete merged.PUBLIC_BASE_PATH;
      }
      const { stdout } = await run(
        process.execPath,
        ["--input-type=module", "-e", script],
        { cwd: rootPath(), env: merged },
      );
      return JSON.parse(stdout.trim().split("\n").pop() ?? "{}") as {
        site: string;
        base: string;
      };
    };
    const normal = await read({ PUBLIC_BASE_PATH: undefined });
    expect(normal.site).toBe("https://machaniconico.github.io");
    expect(normal.base).toBe("/llm-learning");
    const custom = await read({ PUBLIC_BASE_PATH: "/custom" });
    expect(custom.base).toBe("/custom");
    const root = await read({ PUBLIC_BASE_PATH: "/" });
    expect(root.base).toBe("/");
  }, 60_000);
});

describe("Design tokens and typography (static)", () => {
  function styles(): string {
    return listFiles("src/styles", [".css"])
      .map((file) => readText(file))
      .join("\n")
      .toLowerCase();
  }

  it("locks both palettes from the design system", () => {
    const css = styles();
    for (const hex of [
      "#fbfbf9",
      "#f3f3ee",
      "#e2e2dc",
      "#16181d",
      "#525866",
      "#1d4ed8",
      "#c2410c",
      "#0e1116",
      "#151a22",
      "#262d3a",
      "#eceff4",
      "#949eae",
      "#60a5fa",
      "#fb923c",
    ]) {
      expect(css, hex).toContain(hex);
    }
  });

  it("defines the shape, motion and semantic variable tokens", () => {
    const css = styles();
    for (const needle of [
      "--radius-panel",
      "--radius-control",
      "--color-accent",
      "--color-warning",
      "--color-query",
      "--color-key",
      "--color-value",
      "--color-bottleneck",
      "prefers-reduced-motion",
    ]) {
      expect(css, needle).toContain(needle);
    }
    expect(css).toMatch(/--radius-panel:\s*6px/);
    expect(css).toMatch(/--radius-control:\s*4px/);
  });

  it("sets the typography rules without Inter", () => {
    const css = styles();
    for (const needle of [
      "space grotesk",
      "geist",
      "ibm plex sans jp",
      "jetbrains mono",
      "font-variant-numeric: tabular-nums",
      "line-height: 1.8",
      "66ch",
      "text-wrap: balance",
      "letter-spacing: -0.01em",
    ]) {
      expect(css, needle).toContain(needle);
    }
    expect(css).not.toMatch(/font-family[^;}]*\binter\b/);
  });
});
