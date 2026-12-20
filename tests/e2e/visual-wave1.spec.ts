import AxeBuilder from "@axe-core/playwright";
import { test, expect, type Page, type Locator } from "@playwright/test";
import { course } from "../../src/domain/curriculum/course";
import { useTheme } from "./support";

test.use({ viewport: { width: 360, height: 844 }, reducedMotion: "reduce" });
async function audit(page: Page, selectors: string[]) {
  for (const selector of selectors) {
    const frame = page.locator(selector);
    await expect(frame).toBeVisible();
    expect(
      await frame.evaluate(
        (el) =>
          el.scrollWidth <= el.clientWidth &&
          el.getBoundingClientRect().right <= innerWidth,
      ),
    ).toBe(true);
  }
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  const { violations } = await new AxeBuilder({ page })
    .include(selectors.join(","))
    .analyze();
  expect(violations).toEqual([]);
}
async function choose(frame: Locator, index: number) {
  const button = frame.getByRole("button").nth(index);
  const readout = frame.locator(".wave-readout");
  const before = await readout.innerText();
  await button.press("Enter");
  await expect(button).toHaveAttribute("aria-pressed", "true");
  await expect(readout).not.toHaveText(before);
}
for (const theme of ["light", "dark"] as const) {
  test.describe(theme, () => {
    test.beforeEach(async ({ page }) => {
      await useTheme(page, theme);
    });
    test("Home 100dvh and reference pipeline", async ({ page }) => {
      await page.goto("");
      await expect(page.getByTestId("resume-card")).toBeVisible();
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await page.setViewportSize({ width: 390, height: 844 });
      expect(
        await page.evaluate(
          () => document.documentElement.scrollHeight <= innerHeight,
        ),
      ).toBe(true);
      await expect(page.getByTestId("dag-roadmap")).toBeInViewport({
        ratio: 1,
      });
      await page.setViewportSize({ width: 360, height: 844 });
      const open = page.getByRole("button", { name: "全体図", exact: true });
      await open.press("Enter");
      const map = page.locator("#llm-pipeline");
      await choose(map, 4);
      await expect(map.getByRole("link")).toHaveAttribute(
        "href",
        /learn\/m6-sampling-kvcache/,
      );
      await audit(page, ["#llm-pipeline"]);
      await page.keyboard.press("Escape");
      await expect(open).toBeFocused();
      await page.goto("reference");
      await expect(
        map.locator("xpath=ancestor::astro-island"),
      ).not.toHaveAttribute("ssr", "");
      await choose(map, 3);
      await expect(map.getByRole("link")).toHaveCount(2);
      await audit(page, ["#llm-pipeline"]);
    });
    for (const { slug, number: n } of course) {
      test("M" + n + " keyboard, width and axe", async ({ page }) => {
        await page.goto("learn/" + slug);
        const shape = "#stage-implement #M" + n + "-shape",
          failure = "#stage-break #M" + n + "-failure";
        const selectors = [shape, failure];
        const first = page.locator(shape);
        await expect(
          first.locator("xpath=ancestor::astro-island"),
        ).not.toHaveAttribute("ssr", "");
        const code = first.locator("code"),
          start = await code.innerText();
        await first.getByRole("button", { name: "次へ" }).press("End");
        await expect(code).not.toHaveText(start);
        await choose(page.locator(failure), 1);
        for (const kind of [
          ...(n === 5 ? ["triage"] : []),
          ...(n === 7 ? ["sensitivity"] : []),
          ...([2, 3, 6, 7].includes(n) ? ["tradeoff"] : []),
        ]) {
          const selector =
            (kind === "triage" ? "#stage-break" : "#stage-estimate-defend") +
            " #M" +
            n +
            "-" +
            kind;
          selectors.push(selector);
          const frame = page.locator(selector);
          for (let i = 1; i < (await frame.getByRole("button").count()); i++)
            await choose(frame, i);
        }
        if (n === 5) {
          await expect(
            page.getByTestId("prediction-gate").first(),
          ).toBeAttached();
          await expect(page.getByTestId("experiment-result")).toHaveCount(0);
        }
        await audit(page, selectors);
      });
    }
  });
}
