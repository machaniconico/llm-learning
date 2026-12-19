import { expect, test } from "@playwright/test";
import {
  blockingAxeViolations,
  M3_PATH,
  PAGES,
  useTheme,
} from "./support";

const SIZES = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "mobile", width: 390, height: 844 },
] as const;

for (const theme of ["light", "dark"] as const) {
  for (const size of SIZES) {
    test.describe(`axe: ${theme} ${size.name}`, () => {
      test.use({ viewport: { width: size.width, height: size.height } });

      for (const entry of PAGES) {
        test(`${entry.slug} has no critical or serious violations`, async ({ page }) => {
          await useTheme(page, theme);
          await page.goto(entry.path);
          await page.waitForLoadState("networkidle");
          expect(await blockingAxeViolations(page)).toEqual([]);
        });
      }
    });
  }
}

test.describe("axe: interactive surfaces", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("the 3D panel is accessible when ready", async ({ page }) => {
    await page.goto(M3_PATH);
    await expect(page.getByTestId("rope-3d")).toHaveAttribute("data-state", "ready");
    expect(await blockingAxeViolations(page, '[data-testid="rope-3d"]')).toEqual([]);
    await expect(page.getByTestId("rope-3d-canvas")).toHaveAttribute("tabindex", "0");
    await expect(page.getByTestId("rope-3d-canvas")).toHaveAttribute("aria-label", /.+/);
  });

  test("the 3D panel is accessible in its fallback state", async ({ page }) => {
    await page.addInitScript(() => {
      (window as unknown as { __forceCanvasNull: boolean }).__forceCanvasNull = true;
      const original = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, ...args: unknown[]) {
        if (this.getAttribute("data-testid") === "rope-3d-canvas") {
          return null;
        }
        return (original as (...a: unknown[]) => unknown).apply(this, args);
      } as typeof original;
    });
    await page.goto(M3_PATH);
    await expect(page.getByTestId("rope-3d")).toHaveAttribute("data-state", "fallback");
    expect(await blockingAxeViolations(page, '[data-testid="rope-3d"]')).toEqual([]);
  });

  test("the command palette dialog is accessible and keyboard operable", async ({ page }) => {
    await page.goto("");
    await page.keyboard.press("Control+KeyK");
    await expect(page.getByRole("dialog")).toBeVisible();
    expect(await blockingAxeViolations(page)).toEqual([]);
    await expect(page.getByTestId("command-palette-input")).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toBeHidden();
  });

  test("the lab controls are reachable by keyboard", async ({ page }) => {
    await page.goto(M3_PATH);
    await page.getByTestId("rope-m-slider").focus();
    await expect(page.getByTestId("rope-m-slider")).toBeFocused();
    await page.keyboard.press("ArrowRight");
    await expect(page.getByTestId("rope-m-slider")).toHaveAttribute("aria-valuenow", "1");
    await page.getByTestId("variant-gqa").focus();
    await page.keyboard.press("Space");
    await expect(page.getByTestId("variant-gqa")).toHaveAttribute("aria-checked", "true");
  });

  test("the mobile drawer is accessible", async ({ browser }) => {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
    const page = await context.newPage();
    await page.goto(M3_PATH);
    await page.getByTestId("sidebar-toggle").click();
    await expect(page.getByRole("dialog")).toBeVisible();
    expect(await blockingAxeViolations(page)).toEqual([]);
    await context.close();
  });
});
