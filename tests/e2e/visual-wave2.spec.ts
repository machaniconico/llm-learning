import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { useTheme, BASE_PATH } from "./support";
import { loadDiagnostic } from "../helpers/b-flow";
import { diagramCatalog } from "../../src/content/diagrams/catalog";

test.use({ viewport: { width: 360, height: 844 }, reducedMotion: "reduce" });
async function audit(page: Page) {
  await page.evaluate(() => document.fonts.ready.then(() => true));
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual(
    [],
  );
}
for (const theme of ["light", "dark"] as const) {
  test.describe(theme, () => {
    test.beforeEach(async ({ page }) => {
      await useTheme(page, theme);
    });
    test("tensor ranks and combined gallery filters", async ({ page }) => {
      await page.goto("reference");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await expect(
        page.locator(".ledger [data-testid=tensor-rank] svg"),
      ).toHaveCount(15);
      await expect(page.locator("#Q .rank-glyph")).toHaveText("2D");
      await expect(page.locator("#n .rank-glyph")).toHaveText("0D");
      const cards = page.locator("#diagram-gallery a:visible");
      await expect(cards).toHaveCount(diagramCatalog.length);
      await audit(page);
      await page.locator("#gallery-module").selectOption("m5-training-bugzoo");
      await expect(cards).toHaveCount(3);
      await page.locator("#gallery-source").selectOption("fixture");
      await expect(cards).toHaveCount(1);
      await expect(cards).toHaveAttribute(
        "href",
        BASE_PATH + "learn/m5-training-bugzoo#M5-03",
      );
      await page.locator("#gallery-module").selectOption("mini-capstone");
      await expect(cards).toHaveCount(0);
      await page.locator("#gallery-source").selectOption("learner");
      await expect(cards).toHaveCount(2);
      await cards.first().press("Enter");
      await expect(page.locator("#CAP-02")).toBeVisible();
    });
    test("submitted confidence profile", async ({ page }) => {
      await page.goto("diagnostic");
      for (const [i, q] of loadDiagnostic().slice(0, 3).entries()) {
        await page
          .locator(
            'input[name="diag-' +
              q.id +
              '"][value="' +
              (i === 2 ? 1 - q.correctIndex : q.correctIndex) +
              '"]',
          )
          .check();
        await page
          .locator(
            'input[name="diag-confidence-' +
              q.id +
              '"][value="' +
              (i === 1 ? "unsure" : "sure") +
              '"]',
          )
          .check();
      }
      await page.getByTestId("diagnostic-submit").click();
      const result = page.getByTestId("diagnostic-result");
      await expect(result).toHaveAttribute("data-correct-count", "2");
      await expect(
        result.getByTestId("diagnostic-radar").locator("text"),
      ).toHaveCount(8);
      await expect(
        result.getByTestId("confidence-bar").locator("span"),
      ).toHaveCount(3);
      await expect(result).toContainText("自信あり誤答（過信） 1 問");
      await expect(result).toContainText("未習得 28 問");
      await audit(page);
    });
    test("mastery grid, retest and review links", async ({ page }) => {
      await page.goto("progress");
      const cells = page.getByTestId("mastery-heatmap").locator("td a");
      await expect(cells).toHaveCount(48);
      await page.evaluate(
        () =>
          new Promise<void>((resolve, reject) => {
            const req = indexedDB.open("llm-learning");
            req.onerror = () => reject(req.error);
            req.onsuccess = () => {
              const db = req.result;
              const tx = db.transaction(
                ["reviewCards", "moduleProgress"],
                "readwrite",
              );
              tx.objectStore("reviewCards").put({
                id: "q1",
                stage: 0,
                lapses: 0,
                dueAtMs: Date.now() - 1000,
                lastReviewedAtMs: null,
              });
              tx.objectStore("moduleProgress").put({
                moduleId: "M1-AUTOGRAD",
                state: "passed",
                enteredAtMs: Date.now(),
                updatedAtMs: Date.now(),
                ladder: {
                  deriveCompleted: true,
                  implementPassRate: 1,
                  debugCorrectCount: 2,
                  debugTotalCount: 2,
                  estimatePassed: true,
                  defendWritten: true,
                  quizScore: 1,
                },
              });
              tx.oncomplete = () => {
                db.close();
                resolve();
              };
              tx.onabort = () => reject(tx.error);
            };
          }),
      );
      await page.reload();
      await expect(page.locator(".retest")).toContainText("あと7日");
      await expect(page.locator('td a[data-done="true"]')).toHaveCount(6);
      await audit(page);
      await expect(cells.nth(8)).toHaveAttribute(
        "href",
        BASE_PATH + "learn/m2-bpe#stage-break",
      );
      await cells.nth(8).click();
      await expect(page.locator("#stage-break")).toBeVisible();
      await page.goto("review");
      const card = page.getByTestId("review-card");
      await expect(card.locator("a:visible")).toHaveCount(0);
      await card.locator("summary").press("Enter");
      await expect(card.locator("a:visible")).toHaveCount(2);
      await expect(card.locator("a").first()).toHaveAttribute(
        "href",
        BASE_PATH + "learn/m3-attention#M3-01",
      );
      await audit(page);
    });
  });
}
