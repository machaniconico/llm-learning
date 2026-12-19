import { expect, test } from "@playwright/test";
import {
  completeDerive,
  findEmoji,
  collectVisibleStrings,
  EM_DASH,
  M3_PATH,
} from "./support";

test.describe("M3 lesson page structure", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("renders the six stages in canonical order", async ({ page }) => {
    await page.goto(M3_PATH);
    await expect(page.getByRole("heading", { level: 1 })).toContainText("Attention");
    const ids = await page.evaluate(() =>
      Array.from(document.querySelectorAll("section[id^='stage-']")).map((s) => s.id),
    );
    expect(ids).toEqual([
      "stage-intuition",
      "stage-derive",
      "stage-lab",
      "stage-implement",
      "stage-break",
      "stage-estimate-defend",
    ]);
  });

  test("renders KaTeX without errors and highlights code with Shiki", async ({ page }) => {
    await page.goto(M3_PATH);
    expect(await page.locator(".katex").count()).toBeGreaterThan(0);
    expect(await page.locator(".katex-error").count()).toBe(0);
    expect(await page.locator("pre.astro-code").count()).toBeGreaterThan(0);
  });

  test("lists at least two paper references with section or equation pointers", async ({ page }) => {
    await page.goto(M3_PATH);
    const items = page.getByTestId("paper-lineage").locator("li");
    expect(await items.count()).toBeGreaterThanOrEqual(2);
    const texts = await items.allTextContents();
    for (const text of texts) {
      expect(text).toMatch(/§|Eq\.|式/);
    }
  });

  test("offers the three implementation tabs and lazy-loads the editor", async ({ page }) => {
    await page.goto(M3_PATH);
    await expect(page.locator(".cm-editor")).toHaveCount(0);
    const exercise = page.getByTestId("python-exercise");
    const tabs = exercise.getByRole("tab");
    await expect(tabs).toHaveCount(3);
    await expect(tabs.nth(0)).toContainText("Pure NumPy/PyTorch");
    await expect(tabs.nth(1)).toContainText("Production");
    await expect(tabs.nth(2)).toContainText("Kernel Intuition");
    await exercise.scrollIntoViewIfNeeded();
    await expect(page.locator(".cm-editor")).toHaveCount(1, { timeout: 30_000 });
  });

  test("lists break-and-ablate cases for diagnosis", async ({ page }) => {
    await page.goto(M3_PATH);
    expect(await page.getByTestId("debug-case").count()).toBeGreaterThan(0);
  });

  test("keeps authored text free of em-dashes and emoji", async ({ page }) => {
    await page.goto(M3_PATH);
    const strings = await collectVisibleStrings(page);
    expect(strings.filter((text) => EM_DASH.test(text))).toEqual([]);
    expect(findEmoji(strings)).toEqual([]);
  });
});

test.describe("Derivation fill-in", () => {
  test("rejects a wrong derivation and accepts the right one", async ({ page }) => {
    await page.goto(M3_PATH);
    await page.getByTestId("derive-blank-1").fill("d_k^2");
    await page.getByTestId("derive-blank-2").fill("d_k");
    await page.getByTestId("derive-check").click();
    await expect(page.getByTestId("derive-result")).toHaveAttribute("data-correct", "false");
    await completeDerive(page);
  });
});

test.describe("Estimate drill (Fermi, log10 scoring)", () => {
  async function submit(
    page: import("@playwright/test").Page,
    values: { answer: string; unit: string; assumption: string },
  ) {
    await page.getByTestId("estimate-answer").fill(values.answer);
    await page.getByTestId("estimate-unit").fill(values.unit);
    await page.getByTestId("estimate-assumption").fill(values.assumption);
    await page.getByTestId("estimate-submit").click();
  }

  test("scores answers against 4 GiB with the fixed 0.18 tolerance", async ({ page }) => {
    await page.goto(M3_PATH);
    const result = page.getByTestId("estimate-result");
    const assumption = "B=1, h=32, n=8192, fp16";
    const cases: [string, string][] = [
      ["4", "correct"],
      ["6", "correct"],
      ["8", "partial"],
      ["100", "incorrect"],
    ];
    for (const [answer, verdict] of cases) {
      await submit(page, { answer, unit: "GiB", assumption });
      await expect(result).toHaveAttribute("data-verdict", verdict);
    }
  });

  test("rejects a missing assumption and a wrong unit", async ({ page }) => {
    await page.goto(M3_PATH);
    const result = page.getByTestId("estimate-result");
    await submit(page, { answer: "4", unit: "GiB", assumption: "   " });
    await expect(result).toHaveAttribute("data-verdict", "rejected");
    await submit(page, { answer: "4", unit: "GB", assumption: "fp16" });
    await expect(result).toHaveAttribute("data-verdict", "incorrect");
    await submit(page, { answer: "-4", unit: "GiB", assumption: "fp16" });
    await expect(result).toHaveAttribute("data-verdict", "incorrect");
  });
});

test.describe("Defend rubric", () => {
  test("shows the model-answer diff only after a written defense", async ({ page }) => {
    await page.goto(M3_PATH);
    await expect(page.getByTestId("defend-model-diff")).toHaveCount(0);
    await page.getByTestId("defend-input").fill(
      "d_k が大きいと内積の分散が d_k に比例し、softmax が飽和して勾配が消えるため sqrt(d_k) で割る。",
    );
    await page.getByTestId("defend-submit").click();
    await expect(page.getByTestId("defend-model-diff")).toBeVisible();
  });
});

test.describe("Figures", () => {
  test("loads every generated figure with Japanese alt text, caption and HTML labels", async ({ page }) => {
    await page.goto(M3_PATH);
    const figures = page.locator("figure[data-figure-id]");
    const count = await figures.count();
    expect(count).toBeGreaterThanOrEqual(1);
    for (let i = 0; i < count; i += 1) {
      const figure = figures.nth(i);
      await figure.scrollIntoViewIfNeeded();
      const image = figure.locator("img");
      await expect(image).toHaveAttribute("alt", /[\u3040-\u30ff\u4e00-\u9fff]/);
      await expect(image).toHaveAttribute("src", /^\/llm-learning\//);
      await expect(figure.locator("figcaption")).not.toBeEmpty();
      expect(await figure.locator("[data-figure-label]").count()).toBeGreaterThanOrEqual(1);
      await expect
        .poll(() => image.evaluate((img) => (img as HTMLImageElement).naturalWidth))
        .toBeGreaterThan(0);
    }
    const broken = await page.evaluate(() =>
      Array.from(document.images)
        .filter((img) => img.complete && img.naturalWidth === 0)
        .map((img) => img.src),
    );
    expect(broken).toEqual([]);
  });

  test("keeps the lesson readable when an image is blocked", async ({ page }) => {
    await page.route(/\/figures\//, (route) => route.abort());
    await page.goto(M3_PATH);
    const figure = page.locator("figure[data-figure-id]").first();
    await expect(figure.locator("figcaption")).not.toBeEmpty();
    await expect(figure.locator("img")).toHaveAttribute("alt", /.+/);
    await expect(page.getByRole("heading", { level: 1 })).toContainText("Attention");
  });
});
