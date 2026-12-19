import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import path from "node:path";
import { M3_PATH } from "./support";

interface Ledger {
  symbols: { id: string }[];
}

const ledger = JSON.parse(
  readFileSync(path.join(process.cwd(), "src", "content", "glossary", "notation.json"), "utf8"),
) as Ledger;

test.describe("Peripheral pages", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("/reference lists every symbol of the notation ledger", async ({ page }) => {
    await page.goto("reference");
    const rows = page.getByTestId("reference-row");
    await expect(rows).toHaveCount(ledger.symbols.length);
    const ids = await rows.evaluateAll((nodes) => nodes.map((n) => n.getAttribute("data-notation-id")));
    expect(ids.slice().sort()).toEqual(ledger.symbols.map((s) => s.id).sort());
    expect(await page.locator(".katex-error").count()).toBe(0);
  });

  test("/review starts empty and the badge agrees", async ({ page }) => {
    await page.goto("review");
    await expect(page.getByTestId("review-empty")).toBeVisible();
    await expect(page.getByTestId("review-card")).toHaveCount(0);
    await expect(page.getByTestId("srs-badge")).toHaveText("Review: 0");
  });

  test("/progress offers backup controls", async ({ page }) => {
    await page.goto("progress");
    await expect(page.getByTestId("export-json")).toBeVisible();
    await expect(page.getByTestId("import-file")).toBeAttached();
  });
});

test.describe("Mobile 390px lesson flow", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("the M3 page has no horizontal scroll and a usable lab", async ({ page }) => {
    await page.goto(M3_PATH);
    await page.waitForLoadState("networkidle");
    const widths = await page.evaluate(() => ({
      scroll: document.documentElement.scrollWidth,
      client: document.documentElement.clientWidth,
    }));
    expect(widths.scroll).toBeLessThanOrEqual(widths.client);

    await page.getByTestId("attention-rope-lab").scrollIntoViewIfNeeded();
    await page.getByTestId("variant-gqa").click();
    await expect(page.getByTestId("variant-gqa")).toHaveAttribute("aria-checked", "true");
    await page.getByTestId("rope-m-slider").focus();
    await page.keyboard.press("End");
    await expect(page.getByTestId("rope-2d")).toHaveAttribute("data-m", "512");
  });

  test("long math scrolls inside its block rather than the page", async ({ page }) => {
    await page.goto(M3_PATH);
    await page.waitForLoadState("networkidle");
    const overflowing = await page.evaluate(() =>
      Array.from(document.querySelectorAll(".katex-display")).filter((el) => {
        const style = getComputedStyle(el);
        return el.scrollWidth > el.clientWidth && style.overflowX === "visible";
      }).length,
    );
    expect(overflowing).toBe(0);
  });

  test("the Python exercise is reachable and shows its three tabs", async ({ page }) => {
    await page.goto(M3_PATH);
    const exercise = page.getByTestId("python-exercise");
    await exercise.scrollIntoViewIfNeeded();
    await expect(exercise.getByRole("tab")).toHaveCount(3);
    await expect(page.getByTestId("python-run")).toBeVisible();
    await expect(page.getByTestId("python-grade")).toBeVisible();
  });
});
