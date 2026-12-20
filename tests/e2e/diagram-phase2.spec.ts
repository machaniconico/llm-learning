import { expect, test } from "@playwright/test";
import { useTheme } from "./support";
import { diagramCatalog } from "../../src/content/diagrams/catalog";

for (const slug of ["m2-bpe", "m3-attention", "m4-transformer-gpt"]) {
  test(slug + " keeps diagrams within the mobile stage", async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await useTheme(page, "dark");
    await page.goto("learn/" + slug);
    for (const entry of diagramCatalog.filter((d) => d.slug === slug)) {
      const frame = page.locator("#" + entry.stage + " #" + entry.id);
      await expect(frame).toBeVisible();
      await expect(frame).toHaveAttribute(
        "data-testid",
        entry.source === "concept" ? "concept-diagram" : "live-diagram",
      );
      expect(
        await frame.evaluate(
          (el) =>
            el.scrollWidth <= el.clientWidth &&
            el.getBoundingClientRect().right <= window.innerWidth,
        ),
      ).toBe(true);
    }
  });
}
test("BPE steps update the vocabulary and reset for overlapping pairs", async ({
  page,
}) => {
  await page.goto("learn/m2-bpe");
  const frame = page.locator("#M2-02");
  await frame.getByRole("button", { name: "次へ" }).press("End");
  await expect(frame).toContainText("257 → 258");
  await frame.locator("select").selectOption("aaa");
  await expect(frame).toContainText("256 → 257");
  await expect(frame).toContainText("1 か所");
  await page.locator("#M2-03 input").press("End");
  await expect(page.locator("#M2-03")).toContainText("2064");
});
test("attention follows the selected rows and links math while focused", async ({
  page,
}) => {
  await page.goto("learn/m3-attention");
  const frame = page.locator("#M3-01");
  const next = frame.getByRole("button", { name: "次へ" });
  await next.focus();
  for (const [step, id] of [
    "dot",
    "scale",
    "attention",
    "attention",
    "attention",
  ].entries()) {
    if (step) await next.press("ArrowRight");
    await expect(page.locator("[data-math-id].diagram-linked")).toHaveAttribute(
      "data-math-id",
      id,
    );
  }
  await expect(frame.locator(".diagram-result b")).toContainText("7.523");
  await frame.locator("select").first().selectOption("0");
  await frame.locator("select").last().selectOption("1");
  await next.press("ArrowLeft");
  await next.press("ArrowLeft");
  await expect(frame.locator(".diagram-result b")).toContainText("−∞");
  await page.locator("#M3-02 select").focus();
  await expect(page.locator(".diagram-linked")).toHaveCount(0);
  await page.locator("#M3-02 select").selectOption("1");
  await expect(page.locator("#M3-02 .diagram-result")).toContainText("50%");
  await page.locator("#M3-03 select").selectOption("2");
  await expect(page.locator("#M3-03")).toContainText("128.00 MiB");
});
test("GPT exposes both LN paths and a separate output layer when untied", async ({
  page,
}) => {
  await page.goto("learn/m4-transformer-gpt");
  const frame = page.locator("#stage-break #M4-02");
  await expect(frame).toContainText("Pre-LN");
  await expect(frame).toContainText("Post-LN");
  await frame.locator("input").press("End");
  await expect(frame).toContainText("加算結果は 6");
  await frame.locator("select").focus();
  await expect(page.locator("[data-math-id].diagram-linked")).toHaveAttribute(
    "data-math-id",
    "split",
  );
  await page.locator("#M4-03").getByRole("switch").click();
  await expect(page.locator("#M4-03")).toContainText(
    "38,597,376 個の重みを追加",
  );
});
