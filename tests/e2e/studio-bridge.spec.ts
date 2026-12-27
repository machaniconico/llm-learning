import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { useTheme } from "./support";

const studioUrl = "http://127.0.0.1:8765/";
const evaluationCommand =
  "cd studio && uv run llm eval --run-id pretrain --which best";

const routes = [
  {
    path: "capstone",
    title: "Small LLM Studio フルコース",
    tab: "guide",
    related: { label: "定量評価を開く", tab: "inspector" },
    highlights: [
      "日本語ゼロからコース",
      "SFT/LoRA → DPO → GRPO",
      "INT8 / HF / GGUF",
      "定量評価",
      "FP32 比較",
    ],
  },
  {
    path: "learn/m8-eval-statistics",
    title: "定量評価パネルでモデルの性能を測る",
    tab: "inspector",
    related: { label: "日本語ゼロからコースを開く", tab: "guide" },
    highlights: ["Perplexity", "DPO 勝率", "GRPO 算数正答率"],
  },
  {
    path: "learn/m6-sampling-kvcache",
    title: "サンプリング条件と生成結果を比べる",
    tab: "chat",
    related: { label: "Model Inspector を開く", tab: "inspector" },
    highlights: ["Before / After", "INT8 / HF Llama", "FP32 比較"],
  },
] as const;

test.describe("Studio bridge at 375px", () => {
  test.use({ viewport: { width: 375, height: 812 } });

  for (const { path, title, tab, related, highlights } of routes) {
    test(`${path} shows Studio links and fits the viewport`, async ({
      page,
    }) => {
      await page.goto(path);
      const bridge = page.getByRole("region", { name: title, exact: true });
      await expect(bridge).toBeVisible();
      const list = bridge.getByRole("list", { name: "試せる機能" });
      await expect(list).toHaveClass("studio-highlights");
      await expect(list.getByRole("listitem")).toHaveText([...highlights]);

      const actions = bridge.locator(".studio-actions");
      const primaryLink = actions.getByRole("link", {
        name: /^Small LLM Studio を開く.*新しいタブ/,
      });
      const relatedLink = actions.getByRole("link", {
        name: new RegExp(`^${related.label}\\s*（新しいタブ）$`),
      });
      await expect(primaryLink).toHaveAttribute("href", `${studioUrl}#${tab}`);
      await expect(relatedLink).toHaveAttribute(
        "href",
        `${studioUrl}#${related.tab}`,
      );
      for (const link of await actions.getByRole("link").all()) {
        await expect(link).toHaveAttribute("target", "_blank");
        await expect(link).toHaveAttribute("rel", "noopener noreferrer");
        await expect(link).toHaveAccessibleName(/新しいタブ/);
      }

      await expect(
        bridge.getByRole("button", { name: "起動コマンドをコピー" }),
      ).toBeVisible();
      await page.evaluate(() => document.fonts.ready);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(375);
      expect(await bridge.evaluate((el) => el.scrollWidth)).toBeLessThanOrEqual(
        await bridge.evaluate((el) => el.clientWidth),
      );

      for (const control of await bridge
        .getByRole("link")
        .or(bridge.getByRole("button"))
        .all()) {
        const bounds = await control.boundingBox();
        expect(bounds?.height).toBeGreaterThanOrEqual(44);
        expect(bounds?.width).toBeGreaterThanOrEqual(44);
      }
    });
  }
});

test("M8 copies the launch and evaluation commands by keyboard", async ({
  page,
}) => {
  await page.addInitScript(() => {
    let copiedText = "";
    Object.defineProperty(navigator, "clipboard", {
      value: {
        writeText: async (text: string) => {
          copiedText = text;
        },
        readText: async () => copiedText,
      },
    });
  });
  await page.goto("learn/m8-eval-statistics");
  const bridge = page.getByRole("region", {
    name: "定量評価パネルでモデルの性能を測る",
  });
  await expect(
    bridge.locator("xpath=ancestor::astro-island"),
  ).not.toHaveAttribute("ssr", "");
  await expect(bridge).toContainText("uv run llm kit prepare");
  await expect(
    bridge.getByText(evaluationCommand, { exact: true }),
  ).toBeVisible();

  for (const [label, command] of [
    ["起動コマンド", "cd studio && uv run llm studio"],
    ["実験コマンド", evaluationCommand],
  ]) {
    const copy = bridge.getByRole("button", { name: `${label}をコピー` });
    await copy.press("Enter");
    await expect(copy).toBeFocused();
    await expect
      .poll(() => page.evaluate(() => navigator.clipboard.readText()))
      .toBe(command);
  }
  await expect(bridge.getByRole("status", { name: "" })).toHaveText([
    "コピーしました",
    "コピーしました",
  ]);
});

for (const theme of ["light", "dark"] as const) {
  test(`Studio bridge meets text contrast in ${theme} mode`, async ({
    page,
  }) => {
    await useTheme(page, theme);
    await page.goto("capstone");
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    const { violations } = await new AxeBuilder({ page })
      .include("#studio-experiment")
      .withRules(["color-contrast"])
      .analyze();
    expect(violations).toEqual([]);
  });
}
