import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { pasteIntoEditor, M3_PATH, useTheme } from "./support";
import { loadExercise, readTable, DAG_EDGES, DESKTOP } from "../helpers/b-flow";

test.use({ viewport: DESKTOP, reducedMotion: "reduce" });
const lesson = "learn/m1-autograd";

test("段階に合わせて図解・記号・進捗を更新する", async ({ page }) => {
  await page.goto(lesson);
  const rail = page.getByTestId("context-rail");
  await expect(page.locator("main")).toHaveAttribute("data-track", "unified");
  await rail.locator('[data-stage="derive"]').click();
  await expect(rail.locator('[data-stage-state="current"]')).toHaveText(
    /式の導出/,
  );
  await expect(rail.locator('[data-stage-state="done"]')).toHaveCount(1);
  await expect(rail.locator('[data-stage-state="todo"]')).toHaveCount(4);
  await expect(rail).toContainText("残り約 50 分");
  const index = rail.getByRole("navigation", { name: "この段階の図解" });
  await expect(index.getByRole("link")).toHaveCount(2);
  await index.getByText("接線と数値微分").click();
  await expect(page.locator("#M1-03")).toBeInViewport();
  await rail.getByRole("button", { name: "grad" }).click();
  await expect(rail).toContainText("最近の参照");
  await page.getByTestId("sidebar-collapse").click();
  const nodes = page.locator(".fold [role=treeitem][data-state-dot]");
  await expect(nodes).toHaveCount(9);
  await nodes.first().press("End");
  await expect(nodes.last()).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(
    page.getByTestId("stage-indicator").getByRole("link"),
  ).toHaveText([/倍率の考え方/, /実験記録/, /見積もりと実測/, /設計の説明/]);
  await expect(page.locator("#capstone-measure")).toBeAttached();
  await page.getByTestId("stage-indicator").getByText("見積もりと実測").click();
  await expect(page.locator("#capstone-measure")).toBeInViewport();
});
test("検索の候補とキー操作で図解へ移動", async ({ page }) => {
  await page.goto("");
  await page.keyboard.press("Control+k");
  const input = page.getByTestId("command-palette-input");
  await expect(input).toBeFocused();
  const options = page.getByRole("option");
  expect(await options.count()).toBeLessThanOrEqual(12);
  await input.fill("xxxxxxxxzzzz");
  await expect(page.getByRole("dialog").getByRole("status")).toHaveText(
    "見つかりません",
  );
  await input.fill("RoFormer");
  await expect(page.getByRole("group", { name: "論文" })).toContainText(
    "RoFormer",
  );
  await input.fill("図解");
  await expect(options).toHaveCount(27);
  await input.fill("M1-0");
  await expect(options).toHaveCount(3);
  await input.press("ArrowUp");
  await expect(options.last()).toHaveAttribute("aria-selected", "true");
  await input.press("ArrowDown");
  await input.press("ArrowDown");
  await expect(options.nth(1)).toHaveAttribute("aria-selected", "true");
  await input.press("Enter");
  await expect(page).toHaveURL(/m1-autograd\/?#M1-02$/);
  await expect(page.locator("#M1-02")).toBeInViewport();
});
for (const width of [360, 791, 1279]) {
  test(width + "px の本文を保持して記号を参照", async ({ page }) => {
    await page.setViewportSize({ width, height: 800 });
    await page.goto(M3_PATH);
    await expect(page.locator("main")).toHaveAttribute("data-track", "unified");
    const button = page.locator('main button[data-notation-id="d_k"]').first();
    await button.click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    const bar = page.getByTestId("mini-inspector");
    await expect(bar).toBeVisible();
    await expect(bar.locator("code")).not.toBeEmpty();
    await expect(bar.locator("p")).not.toBeEmpty();
    if (width >= 791)
      await expect(page.getByTestId("stage-progress-strip")).toBeInViewport();
    await page.keyboard.press("Escape");
    await expect(bar).toBeHidden();
    await expect(button).toBeFocused();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  });
}
test("DAG の前提と次の教材を区別し、360px で縦積みにする", async ({ page }) => {
  await page.goto("");
  const road = page.getByTestId("dag-roadmap");
  const edges = road.locator("svg path");
  await expect(edges).toHaveCount(DAG_EDGES.length);
  expect(
    await edges.evaluateAll((nodes) =>
      nodes.every((n) => n.getAttribute("d")?.includes("C")),
    ),
  ).toBeTruthy();
  const cards = road.getByRole("link");
  await cards.nth(3).focus();
  await expect(road.locator('a[data-relation="parent"]')).toHaveCount(2);
  await expect(road.locator('a[data-relation="child"]')).toHaveCount(2);
  await cards.nth(2).hover();
  await expect(road.locator('path[data-relation="child"]')).toHaveCount(2);
  await page.setViewportSize({ width: 360, height: 800 });
  expect(
    await cards.evaluateAll(
      (nodes) => new Set(nodes.map((n) => n.getBoundingClientRect().left)).size,
    ),
  ).toBe(1);
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(360);
});
test("視点を切り替えても本文と図解を保持する", async ({ page }) => {
  await page.goto(lesson + "#stage-derive");
  await page.getByTestId("track-research").click();
  await expect(
    page.locator('main [data-testid="math-block"]').first(),
  ).toHaveAttribute("data-track-focus", "research");
  await expect(page.locator("#M1-02")).toHaveAttribute(
    "data-track",
    "research",
  );
  await page.keyboard.press("ArrowRight");
  await expect(page.locator("#M1-02 .diagram-controls")).toHaveAttribute(
    "data-track-focus",
    "systems",
  );
  await expect(page.locator(".lens")).toContainText(/強調 [1-9]/);
  await expect(page).toHaveURL(/track=systems#stage-derive$/);
});
test("予測前に結果を出さず、実行後に差分を表示", async ({ page }) => {
  await page.goto("capstone");
  const gate = page.getByTestId("prediction-gate");
  const step = gate.locator('[aria-current="step"]');
  await expect(step).toContainText("Step 1");
  await gate
    .getByTestId("prediction-text")
    .fill("残差接続があると勾配が伝わりやすいため");
  await gate.getByRole("radio").first().check();
  await expect(step).toContainText("Step 2");
  await expect(gate.getByTestId("experiment-result")).toHaveCount(0);
  await gate.getByTestId("prediction-submit").click();
  await expect(step).toContainText("Step 3");
  await expect(gate.getByTestId("experiment-result")).toBeVisible();
});
for (const theme of ["light", "dark"] as const) {
  test(theme + " theme axe", async ({ page }) => {
    await useTheme(page, theme);
    for (const url of ["", lesson]) {
      await page.goto(url);
      await page.waitForLoadState("networkidle");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect(
        violations
          .filter((v) => v.impact === "critical" || v.impact === "serious")
          .map((v) => [v.id, v.nodes.map((n) => n.target)]),
      ).toEqual([]);
    }
  });
}

test("下書きのリセットを取り消し、確認後に初期コードを復元", async ({
  page,
}) => {
  await page.goto(lesson);
  const editor = page.getByTestId("python-editor");
  await editor.scrollIntoViewIfNeeded();
  const code = editor.locator(".cm-content");
  await expect(code).toBeVisible();
  const draft = async () =>
    (await readTable(page, "codeDrafts")).find(
      (row) => row.exerciseId === "m1-autograd",
    )?.code;
  await pasteIntoEditor(page, "print(42)");
  const reset = page.getByRole("button", { name: "初期コードに戻す" });
  await reset.click();
  await page.getByRole("button", { name: "キャンセル" }).click();
  await expect(code).toContainText("print(42)");
  await reset.click();
  await page.getByRole("button", { name: "戻す", exact: true }).click();
  await expect.poll(draft).toBe(loadExercise("m1-autograd").starterCode);
  await expect(code).toContainText("class Value");
});
