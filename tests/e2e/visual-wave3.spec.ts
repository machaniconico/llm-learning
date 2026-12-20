import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { BASE_PATH, useTheme } from "./support";
import { diagramCatalog } from "../../src/content/diagrams/catalog";

test.use({ viewport: { width: 360, height: 844 }, reducedMotion: "reduce" });
for (const theme of ["light", "dark"] as const) {
  for (const [slug, answer, impact] of [
    ["m1-autograd", "a", "6 + 1 = 7"],
    ["m3-attention", "2-3", "0.375"],
    ["m4-transformer-gpt", "skip", "入力勾配"],
    ["m6-sampling-kvcache", "3-2", "4 位置分"],
  ] as const) {
    test(
      theme + " " + slug + " optional diagnosis and recap",
      async ({ page }) => {
        await useTheme(page, theme);
        await page.goto("learn/" + slug);
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        const recap = page.getByTestId("chapter-summary");
        await expect(recap).toBeVisible();
        const links = recap.getByRole("link");
        await expect(links).toHaveCount(3);
        for (const entry of diagramCatalog.filter((e) => e.slug === slug)) {
          await expect(links.filter({ hasText: entry.title })).toHaveAttribute(
            "href",
            BASE_PATH + "learn/" + slug + "#" + entry.id,
          );
          await expect(page.locator("#" + entry.id)).toBeVisible();
        }
        const quiz = page.locator("#stage-break").getByTestId("spot-the-bug");
        const spots = quiz.locator("svg [role=button]");
        const live = quiz.locator('[aria-live="polite"]');
        const target = quiz.locator(`[data-spot="${answer}"]`);
        const reset = quiz.getByRole("button", { name: "リセット" });
        await spots.first().click();
        await expect(live).toHaveText(/^不正解.{12,}/s);
        await target.click();
        await expect(live).toHaveText(/^正解/);
        await expect(live).toContainText(impact);
        await reset.click();
        await expect(quiz.locator('[aria-pressed="true"]')).toHaveCount(0);
        await expect(live).toContainText("選んでください");
        await spots.first().focus();
        await page.keyboard.press("Tab");
        await expect(spots.nth(1)).toBeFocused();
        await page.keyboard.press("Enter");
        await expect(live).toHaveText(/^不正解/);
        await page.keyboard.press("ArrowRight");
        await expect(spots.nth(2)).toBeFocused();
        await target.press("Space");
        await expect(live).toHaveText(/^正解/);
        await expect(target).toHaveAttribute("aria-pressed", "true");
        await page.evaluate(() => document.fonts.ready.then(() => true));
        expect(
          await page.evaluate(() => document.documentElement.scrollWidth),
        ).toBeLessThanOrEqual(360);
        const { violations } = await new AxeBuilder({ page }).analyze();
        expect(
          violations.map((v) => [v.id, v.nodes.map((n) => n.target)]),
        ).toEqual([]);
        await links.first().click();
        await expect(page.locator(":target")).toBeInViewport();
      },
    );
  }
}
