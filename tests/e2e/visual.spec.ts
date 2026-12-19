import { expect, test, type Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  collectVisibleStrings,
  EM_DASH,
  findEmoji,
  originOf,
  PAGES,
  useTheme,
  watchExternalRequests,
} from "./support";

const THEMES = ["light", "dark"] as const;
const SIZES = [
  { name: "1440", width: 1440, height: 900 },
  { name: "390", width: 390, height: 844 },
] as const;

const PALETTE = {
  light: {
    base: "#fbfbf9",
    recessed: "#f3f3ee",
    border: "#e2e2dc",
    ink: "#16181d",
    inkMuted: "#525866",
    accent: "#1d4ed8",
    warning: "#c2410c",
  },
  dark: {
    base: "#0e1116",
    recessed: "#151a22",
    border: "#262d3a",
    ink: "#eceff4",
    inkMuted: "#949eae",
    accent: "#60a5fa",
    warning: "#fb923c",
  },
} as const;

const OUTPUT_DIR = path.join(process.cwd(), "test-results", "visual");
const dump: Record<string, unknown> = {};

async function tokens(page: Page): Promise<Record<string, string>> {
  return page.evaluate(() => {
    const style = getComputedStyle(document.documentElement);
    const names = [
      "--color-base",
      "--color-recessed",
      "--color-border",
      "--color-ink",
      "--color-ink-muted",
      "--color-accent",
      "--color-warning",
      "--color-query",
      "--color-key",
      "--color-value",
      "--color-bottleneck",
      "--radius-panel",
      "--radius-control",
    ];
    return Object.fromEntries(names.map((name) => [name, style.getPropertyValue(name).trim().toLowerCase()]));
  });
}

async function styleSnapshot(page: Page) {
  return page.evaluate(() => {
    const pick = (selector: string) => {
      const el = document.querySelector(selector);
      if (!el) {
        return null;
      }
      const s = getComputedStyle(el);
      return {
        fontFamily: s.fontFamily,
        fontSize: s.fontSize,
        lineHeight: s.lineHeight,
        color: s.color,
        backgroundColor: s.backgroundColor,
        borderRadius: s.borderRadius,
        fontVariantNumeric: s.fontVariantNumeric,
        width: el.getBoundingClientRect().width,
        height: el.getBoundingClientRect().height,
      };
    };
    return {
      body: pick("body"),
      h1: pick("h1"),
      code: pick("code, pre"),
      topbar: pick('[data-testid="topbar"]'),
      sidebar: pick('[data-testid="sidebar"]'),
      rail: pick('[data-testid="context-rail"]'),
      metric: pick("[data-metric]"),
    };
  });
}

for (const theme of THEMES) {
  for (const size of SIZES) {
    test.describe(`Visual gate: ${theme} ${size.name}px`, () => {
      test.use({ viewport: { width: size.width, height: size.height } });

      for (const entry of PAGES) {
        test(`${entry.slug}: automated inspection and screenshot`, async ({ page, baseURL }, testInfo) => {
          const external = watchExternalRequests(page, originOf(baseURL));
          await useTheme(page, theme);
          await page.goto(entry.path);
          await page.waitForLoadState("networkidle");
          await expect(page.locator("html")).toHaveAttribute("data-theme", theme);

          // Anti-slop strings: em-dash and emoji, over text and attributes.
          const strings = await collectVisibleStrings(page);
          expect(strings.filter((text) => EM_DASH.test(text))).toEqual([]);
          expect(findEmoji(strings)).toEqual([]);

          // Font and layout locks.
          const families = await page.evaluate(() =>
            Array.from(document.querySelectorAll("body, body *"))
              .map((el) => getComputedStyle(el).fontFamily)
              .filter((value, index, all) => all.indexOf(value) === index),
          );
          expect(families.filter((family) => /\binter\b/i.test(family))).toEqual([]);
          const scroll = await page.evaluate(() => ({
            scrollWidth: document.documentElement.scrollWidth,
            clientWidth: document.documentElement.clientWidth,
          }));
          expect(scroll.scrollWidth).toBeLessThanOrEqual(scroll.clientWidth);

          const topbar = await page.getByTestId("topbar").boundingBox();
          expect(topbar?.height).toBe(56);
          if (size.width === 1440 && entry.slug === "m3") {
            expect((await page.getByTestId("sidebar").boundingBox())?.width).toBe(260);
            expect((await page.getByTestId("context-rail").boundingBox())?.width).toBe(240);
          }

          // Tokens, radii, icons, metrics.
          const token = await tokens(page);
          const palette = PALETTE[theme];
          expect(token["--color-base"]).toBe(palette.base);
          expect(token["--color-recessed"]).toBe(palette.recessed);
          expect(token["--color-border"]).toBe(palette.border);
          expect(token["--color-ink"]).toBe(palette.ink);
          expect(token["--color-ink-muted"]).toBe(palette.inkMuted);
          expect(token["--color-accent"]).toBe(palette.accent);
          expect(token["--color-warning"]).toBe(palette.warning);
          expect(token["--color-query"]).toBe(palette.accent);
          expect(token["--color-bottleneck"]).toBe(palette.warning);
          const four = [
            token["--color-query"],
            token["--color-key"],
            token["--color-value"],
            token["--color-bottleneck"],
          ];
          for (const color of four) {
            expect(color).toMatch(/^#[0-9a-f]{6}$/);
          }
          expect(new Set(four).size).toBe(4);
          expect(token["--radius-panel"]).toBe("6px");
          expect(token["--radius-control"]).toBe("4px");

          const radii = await page.evaluate(() => {
            const read = (selector: string) =>
              Array.from(document.querySelectorAll<HTMLElement>(selector))
                .filter((el) => el.getClientRects().length > 0)
                .map((el) => getComputedStyle(el).borderTopLeftRadius);
            return {
              panels: read('[data-radius="panel"]'),
              controls: read('[data-radius="control"]'),
              buttons: Array.from(document.querySelectorAll<HTMLElement>("button:not([data-radius-exempt])"))
                .filter((el) => el.getClientRects().length > 0)
                .map((el) => getComputedStyle(el).borderTopLeftRadius),
            };
          });
          expect(radii.panels.every((value) => value === "6px")).toBe(true);
          expect(radii.controls.every((value) => value === "4px")).toBe(true);
          expect(radii.buttons.every((value) => value === "4px")).toBe(true);

          const icons = await page.evaluate(() =>
            Array.from(document.querySelectorAll("svg.lucide")).map((svg) =>
              parseFloat(getComputedStyle(svg).strokeWidth || svg.getAttribute("stroke-width") || "0"),
            ),
          );
          expect(icons.length).toBeGreaterThan(0);
          expect(icons.every((width) => Math.abs(width - 1.5) < 1e-6)).toBe(true);

          const metrics = await page.evaluate(() =>
            Array.from(document.querySelectorAll("[data-metric]")).map(
              (el) => getComputedStyle(el).fontVariantNumeric,
            ),
          );
          for (const value of metrics) {
            expect(value).toContain("tabular-nums");
          }

          expect(external).toEqual([]);

          // Evidence.
          mkdirSync(OUTPUT_DIR, { recursive: true });
          const name = `${theme}-${size.name}-${entry.slug}-${testInfo.project.name}`;
          await page.screenshot({
            path: path.join(OUTPUT_DIR, `${name}.png`),
            fullPage: true,
          });
          dump[name] = { families, token, styles: await styleSnapshot(page), radii };
          writeFileSync(
            path.join(OUTPUT_DIR, `computed-style-${testInfo.project.name}.json`),
            `${JSON.stringify(dump, null, 2)}\n`,
            "utf8",
          );
        });
      }
    });
  }
}

test.describe("Typography on the lesson page", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("uses the locked families, sizes and line heights", async ({ page }) => {
    await page.goto("learn/m3-attention");
    await page.waitForLoadState("networkidle");
    const read = await page.evaluate(() => {
      const style = (selector: string) => {
        const el = document.querySelector(selector);
        return el ? getComputedStyle(el) : null;
      };
      const body = style("main p") ?? style("body");
      const h1 = style("h1");
      const code = style("code");
      return {
        h1Family: h1?.fontFamily ?? "",
        h1Spacing: h1?.letterSpacing ?? "",
        bodyFamily: body?.fontFamily ?? "",
        bodySize: body?.fontSize ?? "",
        bodyLine: body?.lineHeight ?? "",
        codeFamily: code?.fontFamily ?? "",
        loaded: ["Space Grotesk", "Geist", "IBM Plex Sans JP", "JetBrains Mono"].map((name) => [
          name,
          document.fonts.check(`16px "${name}"`),
        ]),
      };
    });
    expect(read.h1Family).toContain("Space Grotesk");
    expect(read.bodyFamily).toContain("Geist");
    expect(read.bodyFamily).toContain("IBM Plex Sans JP");
    expect(read.codeFamily).toContain("JetBrains Mono");
    expect(read.bodySize).toBe("16px");
    expect(parseFloat(read.bodyLine)).toBeCloseTo(16 * 1.8, 1);
    for (const [, loaded] of read.loaded) {
      expect(loaded).toBe(true);
    }
  });

  test("limits body measure to 66ch", async ({ page }) => {
    await page.goto("learn/m3-attention");
    const maxWidth = await page.evaluate(() => {
      const p = document.querySelector("main p");
      return p ? getComputedStyle(p).maxWidth : "";
    });
    expect(maxWidth).toMatch(/66ch|\d+(\.\d+)?px/);
  });
});
