import { expect, test } from "@playwright/test";
import { M3_PATH, PAGES, useTheme } from "./support";

test.describe("Workbench shell at 1440px", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("lays out the 56px top bar, 260px sidebar and 240px context rail", async ({ page }) => {
    await page.goto(M3_PATH);
    const topbar = await page.getByTestId("topbar").boundingBox();
    const sidebar = await page.getByTestId("sidebar").boundingBox();
    const rail = await page.getByTestId("context-rail").boundingBox();
    expect(topbar?.height).toBe(56);
    expect(sidebar?.width).toBe(260);
    expect(rail?.width).toBe(240);
    await expect(page.getByTestId("topbar")).toContainText("LLM-learning");
  });

  for (const entry of PAGES) {
    test(`keeps a 56px top bar on ${entry.slug}`, async ({ page }) => {
      await page.goto(entry.path);
      const topbar = await page.getByTestId("topbar").boundingBox();
      expect(topbar?.height).toBe(56);
      await expect(page.getByTestId("srs-badge")).toHaveText(/^Review: \d+$/);
    });
  }

  test("collapses the sidebar below 260px", async ({ page }) => {
    await page.goto(M3_PATH);
    await page.getByTestId("sidebar-collapse").click();
    await expect
      .poll(async () => (await page.getByTestId("sidebar").boundingBox())?.width ?? 999)
      .toBeLessThan(260);
  });

  test("shows the curriculum tree with a single M3 root and four-level dots", async ({ page }) => {
    await page.goto(M3_PATH);
    const tree = page.getByTestId("sidebar-tree");
    await expect(tree).toHaveAttribute("role", "tree");
    const items = tree.getByRole("treeitem");
    await expect(items).toHaveCount(1);
    const node = tree.locator('[data-node-id="M3-ATTN"]');
    await expect(node).toHaveAttribute("data-state-dot", "not-started");
    await node.focus();
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/llm-learning\/learn\/m3-attention\/?(\?.*)?(#.*)?$/);
  });

  test("tracks the six lesson stages in the context rail", async ({ page }) => {
    await page.goto(M3_PATH);
    const stages = page.getByTestId("stage-indicator").locator("[data-stage]");
    await expect(stages).toHaveCount(6);
    const names = await stages.evaluateAll((nodes) => nodes.map((n) => n.getAttribute("data-stage")));
    expect(names).toEqual(["intuition", "derive", "lab", "implement", "break", "estimate-defend"]);
    await expect(page.getByTestId("stage-indicator").locator('[aria-current="step"]')).toHaveCount(1);
  });

  test("pins a symbol definition without navigating", async ({ page }) => {
    await page.goto(M3_PATH);
    const before = page.url();
    await page.evaluate(() => {
      (window as unknown as { __kept: boolean }).__kept = true;
    });
    const symbol = page.locator('button[data-notation-id="d_k"]').first();
    await symbol.scrollIntoViewIfNeeded();
    await symbol.click();
    const inspector = page.getByTestId("reference-inspector");
    await expect(inspector).toContainText(/d_k|d_\{k\}/);
    await expect(inspector).toContainText(/[A-Za-z]{4,}/);
    expect(page.url()).toBe(before);
    expect(await page.evaluate(() => (window as unknown as { __kept?: boolean }).__kept)).toBe(true);
  });
});

test.describe("Top bar behaviour", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("offers exactly three tracks and rejects unknown ones", async ({ page }) => {
    await page.goto(`${M3_PATH}?track=bogus`);
    await expect(page.locator('[data-testid^="track-"][role="tab"]')).toHaveCount(3);
    await expect(page.getByTestId("track-unified")).toHaveAttribute("aria-selected", "true");
    await expect(page.getByTestId("track-research")).toHaveAttribute("aria-selected", "false");
    await expect(page.getByTestId("track-systems")).toHaveAttribute("aria-selected", "false");
  });

  test("keeps the query lens and the scroll anchor when switching tracks", async ({ page }) => {
    await page.goto(`${M3_PATH}?track=systems#stage-lab`);
    await expect(page.getByTestId("track-systems")).toHaveAttribute("aria-selected", "true");
    await page.evaluate(() => {
      (window as unknown as { __noReload: boolean }).__noReload = true;
    });
    await page.getByTestId("track-research").click();
    await expect(page.getByTestId("track-research")).toHaveAttribute("aria-selected", "true");
    const url = new URL(page.url());
    expect(url.searchParams.get("track")).toBe("research");
    expect(url.hash).toBe("#stage-lab");
    expect(url.pathname).toBe("/llm-learning/learn/m3-attention");
    expect(await page.evaluate(() => (window as unknown as { __noReload?: boolean }).__noReload)).toBe(true);
    const top = await page.locator("#stage-lab").evaluate((el) => el.getBoundingClientRect().top);
    expect(top).toBeGreaterThanOrEqual(-5);
    expect(top).toBeLessThan(900);
  });

  test("opens the command palette with Ctrl+K and finds the module", async ({ page }) => {
    await page.goto("");
    await page.keyboard.press("Control+KeyK");
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await page.getByTestId("command-palette-input").fill("attention");
    await expect(dialog.getByRole("option").first()).toContainText(/attention/i);
    await page.keyboard.press("Escape");
    await expect(dialog).toBeHidden();
    await page.getByTestId("command-palette-button").click();
    await expect(page.getByRole("dialog")).toBeVisible();
  });

  test("toggles and remembers the theme", async ({ page }) => {
    await page.goto("");
    const html = page.locator("html");
    await expect(html).toHaveAttribute("data-theme", "light");
    await page.getByTestId("theme-toggle").click();
    await expect(html).toHaveAttribute("data-theme", "dark");
    await page.reload();
    await expect(html).toHaveAttribute("data-theme", "dark");
    expect(await page.evaluate(() => localStorage.getItem("llm-learning:theme"))).toBe("dark");
    await page.getByTestId("theme-toggle").click();
    await expect(html).toHaveAttribute("data-theme", "light");
  });

  test("honours a stored dark theme before first paint", async ({ page }) => {
    await useTheme(page, "dark");
    await page.goto("");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  });
});

test.describe("Responsive drawers", () => {
  test("turns the context rail into a drawer below 1280px", async ({ browser }) => {
    const wide = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    await wide.goto(M3_PATH);
    await expect(wide.getByTestId("context-rail")).toBeVisible();
    await expect(wide.getByTestId("rail-toggle")).toBeHidden();
    await wide.close();

    const narrow = await browser.newPage({ viewport: { width: 1279, height: 800 } });
    await narrow.goto(M3_PATH);
    await expect(narrow.getByTestId("context-rail")).toBeHidden();
    await narrow.getByTestId("rail-toggle").click();
    await expect(narrow.getByTestId("context-rail")).toBeVisible();
    await narrow.keyboard.press("Escape");
    await expect(narrow.getByTestId("context-rail")).toBeHidden();
    await narrow.close();
  });

  test("moves the sidebar into a drawer on mobile and navigates from it", async ({ browser }) => {
    const phone = await browser.newPage({ viewport: { width: 390, height: 844 } });
    await phone.goto("");
    await expect(phone.getByTestId("sidebar")).toBeHidden();
    await phone.getByTestId("sidebar-toggle").click();
    const drawer = phone.getByRole("dialog");
    await expect(drawer).toBeVisible();
    await drawer.locator('[data-node-id="M3-ATTN"]').click();
    await expect(phone).toHaveURL(/\/llm-learning\/learn\/m3-attention/);
    await phone.close();
  });
});
