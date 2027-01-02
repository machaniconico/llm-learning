import AxeBuilder from "@axe-core/playwright";
import { test, expect, type Locator, type Page } from "@playwright/test";
import {
  BASE_PATH,
  originOf,
  useTheme,
  watchExternalRequests,
} from "./support";
import data from "../../src/content/models/catalog.json" with { type: "json" };
import {
  assemble,
  defaults,
  filterModels,
  unitPrice,
} from "../../src/domain/models/catalog";
import { parseCatalog } from "../../src/domain/models/schema";

const radarUrl = "http://127.0.0.1:8765/#radar";
const radarName = "Studio Model Radar を開く";
const models = assemble(parseCatalog(data));
const promptPrice = models[0]!.router?.pricingUsdPerToken.prompt;
const expectedPromptPrice =
  promptPrice == null ? "未取得" : "$" + unitPrice(promptPrice);
const add = (page: Page) => page.locator("main article button[aria-pressed]");
async function tabTo(page: Page, target: Locator, reverse = false) {
  for (let i = 0; i < 35; i++) {
    if (await target.evaluate((el) => el === document.activeElement)) return;
    await page.keyboard.press(reverse ? "Shift+Tab" : "Tab");
  }
  await expect(target).toBeFocused();
}
test("static first page, local lessons and both entry points", async ({
  page,
  baseURL,
  browser,
}) => {
  const external = watchExternalRequests(page, originOf(baseURL));
  const staticPage = await browser.newPage({
    javaScriptEnabled: false,
    baseURL,
  });
  await staticPage.goto("models");
  await expect(staticPage.locator("main article")).toHaveCount(24);
  await expect(staticPage.locator("main time")).toHaveAttribute(
    "datetime",
    data.snapshot.updatedAt,
  );
  await expect(staticPage.locator("main article").first()).toContainText(
    data.curated[0]!.openRouterId,
  );
  const radar = staticPage.getByRole("link", { name: radarName, exact: true });
  await expect(radar).toBeVisible();
  await expect(radar).toHaveText(radarName);
  await expect(radar).toHaveAttribute("href", radarUrl);
  await expect(
    staticPage.getByText("cd studio && uv run llm studio", { exact: true }),
  ).toBeVisible();
  const links = await staticPage
    .locator("main a")
    .evaluateAll((els) => els.map((e) => e.getAttribute("href")));
  expect(links.filter((link) => link === radarUrl)).toHaveLength(1);
  links.splice(links.indexOf(radarUrl), 1);
  expect(links.length).toBeGreaterThan(0);
  for (const link of links)
    expect(link).toMatch(/^\/llm-learning\/learn\/[a-z0-9-]+$/);
  await staticPage.close();
  await page.goto("reference");
  await page.getByRole("link", { name: "モデル図鑑" }).click();
  await expect(add(page).first()).toBeEnabled();
  await page.goto("./");
  await page.keyboard.press("Control+k");
  const query = page.getByRole("combobox");
  await query.fill("モデル図鑑");
  await expect(
    page.getByRole("option", { name: "モデル図鑑・LLM モデル比較" }),
  ).toHaveCount(1);
  await query.press("Enter");
  await expect(page).toHaveURL(/\/models\/?$/);
  await expect(add(page).first()).toBeEnabled();
  expect(external).toEqual([]);
});
test("page boundary, filters, selected order, limit, clearing and copy fallback", async ({
  page,
}) => {
  await page.addInitScript(() =>
    Object.defineProperty(navigator, "clipboard", {
      value: {
        writeText: async (id: string) => {
          if (document.body.dataset.copied) throw Error("denied");
          document.body.dataset.copied = id;
        },
      },
    }),
  );
  await page.goto("models");
  const main = page.locator("main");
  const copy = main.getByRole("button", { name: /ID をコピー/ }).first();
  await copy.click();
  await expect(main.getByText("コピーしました")).toBeVisible();
  await expect(page.locator("body")).toHaveAttribute(
    "data-copied",
    data.curated[0]!.openRouterId,
  );
  await copy.click();
  await expect(main.getByText(/手動でコピー/)).toBeVisible();
  const buttons = add(page);
  const compare = main.getByRole("button", { name: "比較する" });
  await expect(compare).toBeDisabled();
  await buttons.nth(1).click();
  await expect(compare).toBeDisabled();
  await expect(buttons).toHaveCount(24);
  await main.getByText("次のページ").click();
  await expect(main.getByText("25〜48件")).toBeVisible();
  await buttons.first().click();
  await expect(compare).toBeEnabled();
  const search = main.getByRole("searchbox");
  await search.fill("該当なしzzz");
  await expect(
    main.getByText("条件に一致するモデルがありません"),
  ).toBeVisible();
  await main.getByText("条件をクリア").click();
  await expect(search).toBeFocused();
  await expect(buttons.nth(1)).toHaveAttribute("aria-pressed", "true");
  await buttons.first().click();
  await expect(buttons.nth(3)).toBeDisabled();
  await compare.click();
  await expect(main.locator("th[scope=col]").nth(1)).toHaveText(
    data.curated[1]!.title,
  );
  await main.getByText("比較を閉じる").click();
  await expect(compare).toBeFocused();
  await buttons.first().click();
  await expect(buttons.nth(3)).toBeEnabled();
  await main.getByText("全解除").click();
  await expect(compare).toBeDisabled();
  const searchModel = models.find(
    (model) =>
      model.router &&
      !model.hub &&
      /[A-Za-z]/.test(model.title) &&
      model.title.includes(" ") &&
      filterModels(models, { ...defaults, query: model.title, source: "hub" })
        .length === 0,
  );
  if (!searchModel) throw Error("No OpenRouter-only title for the search test");
  const fullwidthQuery = searchModel.title
    .replace(/[A-Za-z]/g, (letter) =>
      letter === letter.toUpperCase()
        ? letter.toLowerCase()
        : letter.toUpperCase(),
    )
    .replace(/[!-~]/g, (char) =>
      String.fromCharCode(char.charCodeAt(0) + 0xfee0),
    )
    .replaceAll(" ", "\u3000");
  await search.fill(fullwidthQuery);
  await expect(
    main.getByRole("heading", { name: searchModel.title, exact: true }).first(),
  ).toBeVisible();
  await main.getByLabel("掲載元").selectOption("hub");
  await expect(buttons).toHaveCount(0);
});
test("keyboard comparison, focus return, removal and lesson", async ({
  page,
}) => {
  await page.goto("models");
  const main = page.locator("main");
  const search = main.getByRole("searchbox");
  await expect(search).toBeEnabled();
  await tabTo(page, search);
  await page.keyboard.type(models[0]!.title);
  await page.keyboard.press("Control+a");
  await page.keyboard.press("Backspace");
  await tabTo(page, add(page).first());
  await page.keyboard.press("Space");
  await tabTo(page, add(page).nth(1));
  await page.keyboard.press("Enter");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  const tray = main.getByRole("heading", { name: /比較トレイ/ });
  await expect(tray).toBeFocused();
  const compare = main.getByRole("button", { name: "比較する" });
  await tabTo(page, compare);
  await page.keyboard.press("Enter");
  await expect(main.getByRole("heading", { name: "モデル比較" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(compare).toBeFocused();
  await page.keyboard.press("Space");
  await tabTo(page, main.locator(".model-chips button").last(), true);
  await page.keyboard.press("Enter");
  await expect(tray).toBeFocused();
  await expect(main.getByRole("table")).toHaveCount(0);
  const link = main.locator("article a").first();
  await tabTo(page, link);
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(new RegExp(BASE_PATH + "learn/"));
});
async function checkContrast(target: Locator, pseudo = "") {
  const { opacity, ratio } = await target.evaluate((el, pseudo) => {
    function luminance(color: string) {
      const [r, g, b] = color.match(/\d+/g)!.map((channel) => {
        const c = Number(channel) / 255;
        return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
    }
    const style = getComputedStyle(el, pseudo);
    const fg = luminance(style.color);
    const bg = luminance(getComputedStyle(el).backgroundColor);
    return {
      opacity: style.opacity,
      ratio: (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05),
    };
  }, pseudo);
  expect(opacity).toBe("1");
  expect(ratio).toBeGreaterThanOrEqual(4.5);
}

for (const theme of ["light", "dark"] as const)
  test(
    "responsive comparison and accessibility " + theme,
    async ({ page, baseURL }) => {
      const external = watchExternalRequests(page, originOf(baseURL));
      await useTheme(page, theme);
      await page.emulateMedia({ reducedMotion: "reduce" });
      await page.goto("models");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      const compare = page.getByRole("button", { name: "比較する" });
      await expect(add(page).first()).toBeEnabled();
      await checkContrast(
        page.locator("main").getByRole("searchbox"),
        "::placeholder",
      );
      for (let i = 0; i < 3; i++) {
        if (i < 2) await checkContrast(compare);
        await add(page).nth(i).click();
      }
      await expect(
        page
          .locator("article")
          .first()
          .locator("dl > div")
          .filter({ has: page.getByText("入力単価", { exact: true }) })
          .getByText(expectedPromptPrice, { exact: true })
          .first(),
      ).toBeVisible();
      await page.getByText("VRAM 計算機", { exact: true }).click();
      for (const width of [375, 390, 768, 1024, 1440]) {
        await page.setViewportSize({ width, height: 844 });
        await page.getByRole("button", { name: "比較する" }).click();
        const heading = page.getByRole("heading", { name: "モデル比較" });
        await expect(heading).toBeFocused();
        await expect
          .poll(() => heading.evaluate((el) => el.getBoundingClientRect().top))
          .toBeGreaterThanOrEqual(width <= 790 ? 125 : 56);
        expect(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        ).toBe(true);
        const region = page.getByRole("region", { name: "モデル比較表" });
        if (width < 400) await expect(region).toHaveAttribute("tabindex", "0");
        if (width < 400) {
          await expect(
            page.getByText("横にスクロールして比較できます"),
          ).toBeVisible();
          const cols = region.locator("thead th");
          expect((await cols.first().boundingBox())!.width).toBeLessThan(136);
          expect(
            (await cols.nth(1).boundingBox())!.width,
          ).toBeGreaterThanOrEqual(192);
          await expect(
            region
              .getByRole("row", { name: /^入力単価/ })
              .getByText(expectedPromptPrice, { exact: true })
              .first(),
          ).toBeVisible();
          await region.focus();
          await page.keyboard.press("ArrowRight");
          await expect
            .poll(() => region.evaluate((el) => el.scrollLeft))
            .toBeGreaterThan(0);
        }
        if (width === 375 || width === 1440) {
          const { violations } = await new AxeBuilder({ page })
            .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
            .analyze();
          expect(violations).toEqual([]);
          const small = await page
            .locator("main :is(summary,button,input,select,a)")
            .evaluateAll((els) =>
              els
                .filter(
                  (el) =>
                    el.getBoundingClientRect().width < 44 ||
                    el.getBoundingClientRect().height < 44,
                )
                .map((el) => el.outerHTML),
            );
          expect(small).toEqual([]);
          const overflow = await page.evaluate(() => {
            const root = document.documentElement;
            root.style.zoom = "150%";
            const extra = root.scrollWidth - innerWidth;
            root.style.removeProperty("zoom");
            return extra;
          });
          expect(overflow).toBeLessThanOrEqual(0);
        }
        await page.keyboard.press("Escape");
        await expect(
          page.getByRole("button", { name: "比較する" }),
        ).toBeFocused();
      }
      expect(external).toEqual([]);
    },
  );

test("E1 calculator precision, context and batch stay local", async ({
  page,
  baseURL,
}) => {
  const external = watchExternalRequests(page, originOf(baseURL));
  await page.goto("models");
  await expect(add(page).first()).toBeEnabled();
  await page.getByText("VRAM 計算機").click();
  const panel = page.locator(".model-vram");
  const total = panel.getByRole("status");
  const gpu = (n: number) =>
    panel.getByText(n + " GiB", { exact: true }).locator("..");
  await expect(total).toContainText("5.66 GiB");
  await expect(gpu(8)).toContainText("収まる");
  const precision = panel.getByLabel("重み精度");
  await precision.selectOption("fp16");
  await expect(total).toContainText("17.44 GiB");
  for (const n of [8, 16]) await expect(gpu(n)).toContainText("超過");
  await expect(gpu(24)).toContainText("収まる");
  await precision.selectOption("q4_0");
  const slider = panel.getByRole("slider");
  await slider.press("End");
  await expect(slider).toHaveValue("131072");
  await slider.press("Home");
  await expect(slider).toHaveValue("1024");
  await slider.press("ArrowRight");
  await expect(slider).toHaveValue("2048");
  await panel.getByText("8,192", { exact: true }).click();
  await expect(slider).toHaveValue("8192");
  await expect(total).toContainText("6.21 GiB");
  await panel.getByText("4,096", { exact: true }).click();
  await panel.getByLabel("バッチ").selectOption("2");
  await expect(total).toContainText("6.21 GiB");
  await panel.getByLabel("KV 精度").selectOption("int8");
  await expect(total).toContainText("5.66 GiB");
  expect(external).toEqual([]);
});

test("E2 comparison shares conditions and retains overrides only while selected", async ({
  page,
}) => {
  await page.goto("models");
  const main = page.locator("main");
  const qwen = "Qwen4 35B A3B",
    astra = "GPT-6.3 Astra";
  for (const name of [qwen, astra]) {
    await main
      .locator("article")
      .filter({ has: page.getByRole("heading", { name, exact: true }) })
      .getByText("比較に追加")
      .click();
  }
  await main.getByText("VRAM 計算機").click();
  const compare = main.getByRole("button", { name: "比較する" });
  await compare.click();
  const cells = main
    .getByRole("row", { name: /^推定 VRAM 合計/ })
    .getByRole("cell");
  await expect(cells).toHaveText(["21.22 GiB", "規模を選択"]);
  await expect(main.getByText("名称から推定", { exact: true })).toBeVisible();
  const manual = main.getByLabel(astra + " のモデル規模");
  await manual.selectOption({ label: "8B" });
  await manual.press("Escape");
  await expect(main.getByText(/手動プリセット.*ウェイト非公開/)).toBeVisible();
  await expect(cells).toHaveText(["21.22 GiB", "5.66 GiB"]);
  await main.getByText("比較を閉じる").click();
  await main.getByRole("searchbox").fill("gryphe/mythomax-l2-13b");
  await add(page).first().click();
  await main.getByText("条件をクリア").click();
  await expect(add(page).nth(1)).toBeDisabled();
  await compare.click();
  await expect(main.locator("thead th").nth(1)).toHaveText(qwen);
  await expect(main.locator("thead th").nth(2)).toHaveText(astra);
  await main.locator(".model-vram").getByText("8,192", { exact: true }).click();
  await expect(cells).toHaveText([
    "21.77 GiB",
    "6.21 GiB",
    "上限超過のため保留",
  ]);
  await expect(main.getByText("上限 4,096 tokens を超過")).toBeVisible();
  await expect(
    main.getByRole("row", { name: /^KV キャッシュ/ }).getByRole("cell"),
  ).toHaveText(["1.00 GiB", "1.00 GiB", "上限超過のため保留"]);
  await main.locator(".model-vram").getByText("4,096", { exact: true }).click();
  await expect(cells.last()).toHaveText(/GiB/);
  await main.getByRole("button", { name: astra + " を解除" }).click();
  await add(page).first().click();
  await expect(cells.last()).toHaveText("規模を選択");
  await expect(manual).toHaveValue("");
});

test("E3 Radar opens the local Studio document only on activation", async ({
  page,
  baseURL,
}) => {
  const external = watchExternalRequests(page, originOf(baseURL));
  await page.route("http://127.0.0.1:8765/**", (route) =>
    route.fulfill({ contentType: "text/html", body: "<h1>Radar</h1>" }),
  );
  await page.goto("models");
  await expect(add(page).first()).toBeEnabled();
  expect(external).toEqual([]);
  await page.getByRole("link", { name: radarName }).click();
  await expect(page).toHaveURL(radarUrl);
  await expect(page.getByRole("heading", { name: "Radar" })).toBeVisible();
});
