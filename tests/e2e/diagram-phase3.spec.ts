import { expect, test } from "@playwright/test";
import { useTheme } from "./support";
import { diagramCatalog } from "../../src/content/diagrams/catalog";
import fixture from "../../public/fixtures/m5-training-bugzoo.json" with { type: "json" };

for (const theme of ["dark", "light"] as const) {
  test(
    "Phase 3 diagrams fit the reading column in " + theme,
    async ({ page }) => {
      await page.emulateMedia({ reducedMotion: "reduce" });
      await useTheme(page, theme);
      for (const slug of ["m5-training-bugzoo", "m6-sampling-kvcache"]) {
        await page.goto("learn/" + slug);
        for (const width of [375, 844, 1440]) {
          await page.setViewportSize({
            width,
            height: width === 844 ? 390 : 900,
          });
          for (const entry of diagramCatalog.filter((d) => d.slug === slug)) {
            const frame = page.locator("#" + entry.stage + " #" + entry.id);
            await expect(frame).toBeVisible();
            await expect(frame).toHaveAttribute("data-testid", "live-diagram");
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
test("M5 shows only the selected training series and baseline before prediction", async ({
  page,
}) => {
  await page.goto("learn/m5-training-bugzoo");
  const frame = page.locator("#M5-03");
  await frame.getByRole("slider").press("End");
  for (const [i, item] of fixture.bugZoo.cases.entries()) {
    await frame.locator("select").selectOption(String(i));
    await expect(frame).toHaveAttribute(
      "data-plotted",
      JSON.stringify([
        ...item.record.losses,
        ...fixture.bugZoo.baseline.losses,
      ]),
    );
    await expect(frame).toContainText(
      item.record.losses.at(-1)!.toPrecision(5),
    );
    expect(await frame.evaluate((el) => el.outerHTML)).not.toContain(item.id);
  }
  await frame.getByRole("button", { name: "差の絶対値が最大の点へ" }).click();
  const diffs = fixture.bugZoo.cases
    .at(-1)!
    .record.losses.map((v, i) =>
      Math.abs(v - fixture.bugZoo.baseline.losses[i]!),
    );
  await expect(frame.getByRole("slider")).toHaveValue(
    String(diffs.indexOf(Math.max(...diffs))),
  );
  await expect(page.getByTestId("experiment-result")).toHaveCount(0);
  await expect(page.getByTestId("followup-feedback")).toHaveCount(0);
  await page.locator("#M5-01 input").last().press("End");
  await expect(page.locator("#M5-01")).toContainText("長さ 5 → 5");
  await page.locator("#M5-02 button").last().press("End");
  await expect(page.locator("#M5-02")).toContainText("勾配による更新量");
});
test("M6 supports greedy selection, nucleus steps and cache accounting", async ({
  page,
}) => {
  await page.goto("learn/m6-sampling-kvcache");
  await page.locator("#M6-01 input").press("Home");
  await expect(page.locator("#M6-01")).toHaveAttribute(
    "data-plotted",
    /1,0\]$/,
  );
  const frame = page.locator("#M6-02");
  await frame.locator("button").last().press("End");
  await expect(frame.locator("li")).toHaveText(["B", "D", "E"]);
  await frame.locator("input").last().press("ArrowLeft");
  await expect(frame.locator("li")).toHaveText(["B", "D"]);
  await frame.locator("input").first().press("Home");
  await frame.locator("input").last().press("End");
  await expect(frame.locator("li")).toHaveCount(6);
  await expect(page.locator("#M6-03")).toContainText("10 対 4");
  await page.locator("#M6-03 input").press("End");
  await expect(page.locator("#M6-03")).toContainText("36 対 8");
});
