import { expect, test } from "@playwright/test";
import { M3_PATH, loadQuiz, readStore } from "./support";

test("accepts equivalent Japanese input and rejects a different formula", async ({
  page,
}) => {
  await page.goto(M3_PATH);
  for (const [a, b, correct] of [
    ["d_k ", "sqrt(d_k)", true],
    ["ｄ＿ｋ", "sqrt（d_k）", true],
    ["d_k", "√d_k", true],
    ["d_k^2", "√d_k", false],
    ["d_k", "√d_k + 1", false],
  ] as const) {
    await page.getByTestId("derive-blank-1").fill(a);
    await page.getByTestId("derive-blank-2").fill(b);
    await page.getByTestId("derive-check").click();
    await expect(page.getByTestId("derive-result")).toHaveAttribute(
      "data-correct",
      String(correct),
    );
  }
});
test("keeps the QKV sentence intact and diagrams understandable in monochrome", async ({
  page,
}) => {
  await page.goto(M3_PATH);
  const paragraph = page
    .locator("#stage-intuition p")
    .filter({ has: page.locator("button[data-notation-id=Q]") });
  await expect(paragraph.locator("button")).toHaveCount(3);
  await expect(paragraph).toContainText(
    /Query\s*と\s*Key\s*を照合し、\s*Value/,
  );
  const diagrams = page.locator("figure.diagram");
  await expect(diagrams).toHaveCount(6);
  const comparison = diagrams.filter({
    has: page.locator('svg[aria-label^="スコア4"]'),
  });
  await expect(comparison).toContainText("候補 A");
  await expect(comparison).toContainText("候補 B");
  await expect(comparison.locator("[stroke-dasharray]").first()).toBeAttached();
  await expect(page.locator("#stage-break")).toContainText("実務の落とし穴");
});
test("keeps a grapheme intact and uses all code points for the map seed", async ({
  page,
}) => {
  await page.goto(M3_PATH);
  const input = page.getByTestId("heatmap-tokens");
  const map = page.getByTestId("attention-heatmap");
  await input.fill("ab\u{1F600} xy");
  await expect(map.locator("text").first()).toHaveText("ab\u{1F600}");
  await expect(map.locator("rect")).toHaveCount(4);
  const weight = map.locator("rect").first();
  const first = await weight.getAttribute("data-weight");
  await input.fill("ab\u{1F601} xy");
  await expect(weight).not.toHaveAttribute("data-weight", first!);
});
test("shows pending cards and protects review history and keyboard input", async ({
  page,
}) => {
  const quiz = loadQuiz();
  async function submit() {
    await page.goto(M3_PATH);
    for (const [i, item] of quiz.items.entries()) {
      const block = page.locator('[data-item-id="' + item.id + '"]');
      await block
        .locator('input[value="' + item.correctChoiceId + '"]')
        .check();
      await block
        .locator('input[value="' + (i ? "sure" : "unsure") + '"]')
        .check();
    }
    await page.getByTestId("quiz-submit").click();
    await expect(page.getByTestId("quiz-result")).toBeVisible();
  }
  await submit();
  const badge = page.getByTestId("srs-badge");
  await expect(badge).toHaveText("Review: 1");
  await badge.click();
  await expect(page.getByTestId("review-upcoming")).toContainText(
    quiz.items[0]!.id,
  );
  await expect(badge).toHaveAccessibleDescription(/期限到来 0 件/);
  await page.clock.setFixedTime(Date.now() + 2 * 86400000);
  await page.reload();
  await expect(page.getByTestId("review-card")).toBeVisible();
  await page.keyboard.press("Control+k");
  await expect(page.getByTestId("command-palette-input")).toBeFocused();
  await page.keyboard.press("1");
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("review-card")).toBeVisible();
  expect(await readStore(page, "reviewEvents")).toHaveLength(0);
  await page.keyboard.press("1");
  await expect(page.getByTestId("review-card")).toHaveCount(0);
  const previous = await readStore(page, "reviewCards");
  expect(previous[0]?.lapses).toBe(1);
  await submit();
  expect(await readStore(page, "reviewCards")).toEqual(previous);
});
test("connects formula, diagram and code and provides keyboard tabs", async ({
  page,
}) => {
  await page.goto(M3_PATH);
  for (const [name, style] of Object.entries({
    q: "solid",
    k: "dashed",
    v: "dotted",
  })) {
    const token = page.locator(".katex-html ." + name).first();
    await expect(token).toHaveCSS("border-bottom-style", style);
    const code = page.locator(".code-map ." + name).first();
    await expect(code).toHaveCSS(
      "color",
      await token.evaluate((el) => getComputedStyle(el).color),
    );
    const highlighted = page.locator("pre.astro-code ." + name).first();
    await expect(highlighted).toHaveCSS("border-bottom-style", style);
    await expect(highlighted).toHaveCSS(
      "color",
      await token.evaluate((el) => getComputedStyle(el).color),
    );
    const drawing = page
      .locator("figure.diagram svg text")
      .filter({ hasText: new RegExp("^" + name.toUpperCase() + "　") })
      .first();
    await expect(drawing).toHaveCSS(
      "fill",
      await token.evaluate((el) => getComputedStyle(el).color),
    );
  }
  const tabs = page
    .getByRole("tablist", { name: "実装の視点" })
    .getByRole("tab");
  await tabs.first().focus();
  for (const [key, index] of [
    ["ArrowLeft", 2],
    ["ArrowRight", 0],
    ["End", 2],
    ["Home", 0],
  ] as const) {
    await page.keyboard.press(key);
    await expect(tabs.nth(index)).toBeFocused();
    await expect(tabs.nth(index)).toHaveAttribute("aria-selected", "true");
    await expect(
      page.getByRole("tabpanel", { name: await tabs.nth(index).innerText() }),
    ).toBeVisible();
  }
});
