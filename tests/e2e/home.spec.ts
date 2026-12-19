import { expect, test } from "@playwright/test";
import { completeDerive, M3_PATH } from "./support";

for (const viewport of [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
]) {
  test.describe(`Top page at ${viewport.width}px`, () => {
    test.use({ viewport });

    test("fits the concept, the start card and the DAG roadmap inside 100dvh", async ({ page }) => {
      await page.goto("");
      const concept = page.getByTestId("concept-statement");
      const resume = page.getByTestId("resume-card");
      const roadmap = page.getByTestId("dag-roadmap");
      await expect(concept).toBeVisible();
      await expect(resume).toBeVisible();
      await expect(roadmap).toBeVisible();
      for (const element of [concept, resume, roadmap]) {
        const box = await element.boundingBox();
        expect(box).not.toBeNull();
        expect((box?.y ?? 0) + (box?.height ?? 0)).toBeLessThanOrEqual(viewport.height);
      }
      const scrolls = await page.evaluate(() => ({
        height: document.documentElement.scrollHeight,
        inner: window.innerHeight,
      }));
      expect(scrolls.height).toBeLessThanOrEqual(scrolls.inner);
    });

    test("states the concept in at most two lines", async ({ page }) => {
      await page.goto("");
      const lines = await page.getByTestId("concept-statement").evaluate((el) => {
        const style = getComputedStyle(el);
        const lineHeight = parseFloat(style.lineHeight);
        return el.getBoundingClientRect().height / (Number.isFinite(lineHeight) ? lineHeight : 24);
      });
      expect(lines).toBeLessThanOrEqual(2.05);
    });

    test("reaches M3 from the first visit in two clicks or fewer", async ({ page }) => {
      await page.goto("");
      const link = page.getByTestId("resume-link");
      await expect(link).toHaveAttribute("href", "/llm-learning/learn/m3-attention");
      await link.click();
      await expect(page).toHaveURL(/\/llm-learning\/learn\/m3-attention/);
      await expect(page.getByRole("heading", { level: 1 })).toContainText("Attention");
    });
  });
}

test("switches the start card to a resume card after progress", async ({ page }) => {
  await page.goto(M3_PATH);
  await completeDerive(page);
  await page.goto("");
  const text = (await page.getByTestId("resume-card").textContent()) ?? "";
  expect(text).toMatch(/再開|続き|続ける|Resume|Continue/);
});

test("draws the roadmap from the single M3 node", async ({ page }) => {
  await page.goto("");
  const nodes = page.getByTestId("dag-roadmap").locator("[data-node-id]");
  await expect(nodes).toHaveCount(1);
  await expect(nodes.first()).toHaveAttribute("data-node-id", "M3-ATTN");
  await nodes.first().click();
  await expect(page).toHaveURL(/\/llm-learning\/learn\/m3-attention/);
});
