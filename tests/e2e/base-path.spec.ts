import { expect, test } from "@playwright/test";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { M3_PATH, originOf, PAGES, watchExternalRequests } from "./support";

const DIST = path.join(process.cwd(), "dist");

function walk(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full, out);
    } else {
      out.push(full);
    }
  }
  return out;
}

const ABSOLUTE_ATTRIBUTE = /\b(?:href|src|action|poster|data-src)\s*=\s*["'](\/[^"']*)["']/g;

function offending(value: string): boolean {
  if (value.startsWith("//")) {
    return true;
  }
  return !(value === "/llm-learning" || value.startsWith("/llm-learning/"));
}

test.describe("Build output (dist) is a base-path-safe static site", () => {
  test("exists with the Pages marker and the isolated runner assets", () => {
    expect(existsSync(DIST), "run pnpm build first").toBe(true);
    expect(existsSync(path.join(DIST, ".nojekyll"))).toBe(true);
    expect(existsSync(path.join(DIST, "runner", "index.html"))).toBe(true);
    const runnerFiles = walk(path.join(DIST, "runner")).map((f) => path.relative(DIST, f));
    expect(runnerFiles.some((f) => /pyodide\.asm\.wasm$/.test(f))).toBe(true);
    expect(runnerFiles.some((f) => /numpy/i.test(f))).toBe(true);
    const fonts = existsSync(path.join(DIST, "fonts"))
      ? walk(path.join(DIST, "fonts")).filter((f) => f.endsWith(".woff2"))
      : [];
    expect(fonts.length).toBeGreaterThanOrEqual(3);
    expect(fonts.filter((f) => /(^|[^a-z])inter([^a-z]|$)/i.test(path.basename(f)))).toEqual([]);
  });

  test("has no root-absolute links or assets in any built HTML", () => {
    const pages = walk(DIST).filter((f) => f.endsWith(".html"));
    expect(pages.length).toBeGreaterThanOrEqual(5);
    const bad: string[] = [];
    for (const file of pages) {
      const html = readFileSync(file, "utf8");
      for (const match of html.matchAll(ABSOLUTE_ATTRIBUTE)) {
        const value = match[1] ?? "";
        if (offending(value)) {
          bad.push(`${path.relative(DIST, file)}: ${value}`);
        }
      }
    }
    expect(bad).toEqual([]);
  });

  test("has no root-absolute url() in built CSS", () => {
    const sheets = walk(DIST).filter((f) => f.endsWith(".css"));
    const bad: string[] = [];
    for (const file of sheets) {
      const css = readFileSync(file, "utf8");
      for (const match of css.matchAll(/url\(\s*["']?(\/[^"')]*)/g)) {
        const value = match[1] ?? "";
        if (offending(value)) {
          bad.push(`${path.relative(DIST, file)}: ${value}`);
        }
      }
      expect(css).not.toMatch(/font-family\s*:[^;}]*\bInter\b/i);
    }
    expect(bad).toEqual([]);
  });

  test("references no CDN, remote font or remote script", () => {
    const text = walk(DIST)
      .filter((f) => /\.(html|css|js|mjs)$/.test(f))
      .filter((f) => statSync(f).size < 8_000_000)
      .map((f) => ({ f, body: readFileSync(f, "utf8") }));
    const remote = /(?:src|href)\s*=\s*["']https?:\/\/(?!machaniconico\.github\.io|www\.w3\.org|127\.0\.0\.1:8765(?=[/"'#?]))[^"']+["']|@import\s+url\(\s*["']?https?:|fonts\.(?:googleapis|gstatic)\.com|cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com/;
    const hits = text.filter(({ body }) => remote.test(body)).map(({ f }) => path.relative(DIST, f));
    expect(hits).toEqual([]);
  });

  test("gives the runner a CSP and no external hosts", () => {
    const html = readFileSync(path.join(DIST, "runner", "index.html"), "utf8");
    expect(html).toMatch(/Content-Security-Policy/i);
    const policy = /content="([^"]*)"/i.exec(html.slice(html.search(/Content-Security-Policy/i)))?.[1] ?? "";
    expect(policy).not.toMatch(/https?:\/\//);
    expect(policy).not.toMatch(/\*(?!\.)/);
  });
});

test.describe("Runtime URLs stay under /llm-learning/", () => {
  for (const entry of PAGES) {
    test(`${entry.slug}: every link, asset and request honours the base`, async ({ page, baseURL }) => {
      const external = watchExternalRequests(page, originOf(baseURL));
      const requested: string[] = [];
      page.on("request", (request) => requested.push(new URL(request.url()).pathname));
      await page.goto(entry.path);
      await page.waitForLoadState("networkidle");

      const references = await page.evaluate(() => {
        const values: string[] = [];
        document.querySelectorAll("[href], [src], [action], [poster]").forEach((el) => {
          for (const attribute of ["href", "src", "action", "poster"]) {
            const value = el.getAttribute(attribute);
            if (value) {
              values.push(value);
            }
          }
        });
        return values;
      });
      const bad = references.filter((value) => value.startsWith("/") && offending(value));
      expect(bad).toEqual([]);
      const stray = requested.filter(
        (p) => p !== "/favicon.ico" && !p.startsWith("/llm-learning/"),
      );
      expect(stray).toEqual([]);
      expect(external).toEqual([]);
    });
  }

  test("serves the app at the base and nothing at the bare root", async ({ page, baseURL }) => {
    const origin = originOf(baseURL);
    const base = await page.request.get(`${origin}/llm-learning/`);
    expect(base.status()).toBe(200);
    const rootAsset = await page.request.get(`${origin}/runner/index.html`);
    expect(rootAsset.status()).toBe(404);
    await page.goto(M3_PATH);
    expect(new URL(page.url()).pathname).toMatch(/^\/llm-learning\/learn\/m3-attention/);
  });
});
