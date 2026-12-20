import { expect, test } from "@playwright/test";
import { diagramCatalog } from "../../src/content/diagrams/catalog";
import { useTheme } from "./support";

for (const theme of ["light", "dark"] as const) {
  test(
    "Phase 4 diagrams fit the reading column in " + theme,
    async ({ page }) => {
      await useTheme(page, theme);
      await page.emulateMedia({ reducedMotion: "reduce" });
      for (const slug of [
        "m7-scaling-estimation",
        "m8-eval-statistics",
        "mini-capstone",
      ]) {
        await page.goto(
          slug === "mini-capstone" ? "capstone" : "learn/" + slug,
        );
        for (const width of [375, 1440]) {
          await page.setViewportSize({ width, height: 900 });
          for (const item of diagramCatalog.filter((d) => d.slug === slug)) {
            const frame = page.locator("#" + item.stage + " #" + item.id);
            await expect(frame).toBeVisible();
            await expect(frame).toHaveAttribute(
              "data-testid",
              (["concept", "learner"].includes(item.source)
                ? item.source
                : "live") + "-diagram",
            );
            expect(
              await frame.evaluate(
                (el) =>
                  el.scrollWidth <= el.clientWidth &&
                  el.getBoundingClientRect().right <= innerWidth,
              ),
            ).toBe(true);
          }
        }
      }
    },
  );
}
test("parallel budget and scaling axes respond independently", async ({
  page,
}) => {
  await page.goto("learn/m7-scaling-estimation");
  const budget = page.locator("#M7-02");
  await budget.getByRole("slider").first().press("End");
  await expect(budget).toHaveAttribute("data-plotted", "[12,1,24]");
  await budget.getByRole("slider").last().press("End");
  await expect(budget).toHaveAttribute("data-plotted", "[6,0.5,12]");
  await page.getByTestId("scaling-fit-run").click();
  const curve = page.locator("#M7-03 polyline");
  const before = await curve.getAttribute("points");
  await page.locator("#M7-03 select").selectOption("linear");
  await expect(curve).not.toHaveAttribute("points", before!);
});
test("sample size, discordance and cumulative coverage", async ({ page }) => {
  await page.goto("learn/m8-eval-statistics");
  await page.locator("#M8-01 input").press("End");
  await expect(page.locator("#M8-01")).toContainText("0.0250");
  const table = page.locator("#stage-break #M8-02");
  await table.getByRole("slider").first().press("Home");
  await table.getByRole("slider").last().press("Home");
  await expect(table).toContainText("検定できません");
  await expect(table).toHaveAttribute("data-plotted", "[10,0,0,10]");
  const trace = page.locator("#M8-03");
  await trace.getByRole("button", { name: "次へ" }).press("End");
  await expect(trace).toContainText("10 / 12");
  await expect(trace.locator("circle")).toHaveCount(12);
});
test("learner previews recover from invalid input and preserve extreme ratios", async ({
  page,
}) => {
  await page.goto("capstone");
  const curve = page.getByTestId("capstone-loss-curve");
  await curve.fill("３、２, invalid");
  await expect(page.locator("#CAP-02")).toContainText("3 点目");
  await curve.fill("３、２, 1.25");
  await expect(page.locator("#CAP-02 polyline")).toBeVisible();
  await expect(page.locator("#CAP-02")).toHaveAttribute(
    "data-plotted",
    "[3,2,1.25]",
  );
  const diagnosis = page.locator("#CAP-03");
  await page.getByTestId("capstone-estimate").fill("5e-324");
  await page.getByTestId("capstone-measurement").fill("1e309");
  await expect(diagnosis).toContainText("有限");
  await page.getByTestId("capstone-measurement").fill("1e308");
  await page.getByTestId("capstone-estimate-unit").fill("分");
  await page.getByTestId("capstone-measurement-unit").fill("秒");
  await expect(diagnosis).toContainText("単位が異なります");
  await page.getByTestId("capstone-measurement-unit").fill("分");
  await expect(diagnosis).toContainText("必須");
  await expect(diagnosis).toContainText("e+631");
  expect(await diagnosis.innerHTML()).not.toMatch(/NaN|Infinity/);
});
