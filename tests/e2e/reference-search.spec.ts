import { expect, test } from "@playwright/test";

test.use({ viewport: { width: 1440, height: 900 } });

test("reference filters both sections and restores every row on reset", async ({ page }) => {
  await page.goto("reference");
  const query = page.getByRole("searchbox", { name: "記号・用語を検索" });
  await expect(query).toBeVisible();
  const symbols = page.locator("#reference-notation [data-reference-search]");
  const terms = page.locator("#reference-terms [data-reference-search]");
  const totalSymbols = await symbols.count();
  const totalTerms = await terms.count();
  expect(totalSymbols).toBeGreaterThan(1);
  expect(totalTerms).toBeGreaterThan(1);

  async function counts(s: number, t: number) {
    await expect(symbols.filter({ visible: true })).toHaveCount(s);
    await expect(terms.filter({ visible: true })).toHaveCount(t);
    await expect(page.locator("#reference-count")).toHaveText(`記号 ${s} 件、用語 ${t} 件`);
    await expect(page.locator("#reference-notation [data-reference-empty]")).toBeVisible({ visible: !s });
    await expect(page.locator("#reference-terms [data-reference-empty]")).toBeVisible({ visible: !t });
  }

  await counts(totalSymbols, totalTerms);
  await query.fill("学習率");
  await expect(page.locator("#eta")).toBeVisible();
  await expect(page.locator("#Q")).toBeHidden();
  await counts(1, 0);

  const url = page.url();
  const mixed = "　ＧＱＡ  aTtEnTiOn　";
  await query.fill(mixed);
  await counts(0, 1);
  await expect(page.locator("#term-gqa")).toBeVisible();
  await query.press("Enter");
  await expect(page).toHaveURL(url);
  await expect(query).toHaveValue(mixed);
  await counts(0, 1);
  await expect(page.locator("#term-gqa")).toBeVisible();

  await query.fill("GQA 該当なし");
  await counts(0, 0);
  await page.getByRole("button", { name: "クリア", exact: true }).click();
  await expect(query).toHaveValue("");
  await expect(query).toBeFocused();
  await counts(totalSymbols, totalTerms);
});

test("direct links and repeated palette selections reveal a filtered term", async ({ page }) => {
  await page.goto("reference#term-gqa");
  const target = page.locator("#term-gqa");
  await expect(target).toBeInViewport();
  await page.goto("reference");
  const query = page.getByRole("searchbox", { name: "記号・用語を検索" });
  for (let selection = 0; selection < 2; selection++) {
    await query.fill("学習率");
    await expect(target).toBeHidden();
    await page.getByTestId("command-palette-button").click();
    await page.getByTestId("command-palette-input").fill("GQA");
    await page.getByRole("dialog").locator('a[href$="#term-gqa"]').click();
    await expect(page).toHaveURL(/reference\/?#term-gqa$/);
    await expect(query).toHaveValue("");
    await expect(target).toBeInViewport();
  }
});
