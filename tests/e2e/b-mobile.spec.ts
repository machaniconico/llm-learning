import { expect, test } from '@playwright/test';
import { ALL_PAGES, MOBILE, MODULES, hydrated, loadDiagnostic, scrollThrough } from '../helpers/b-flow';

test.use({ viewport: MOBILE });

for (const pg of ALL_PAGES) {
  test(`Mobile ${pg.key}: no horizontal scroll at 390 and the lab fits`, async ({ page }) => {
    test.setTimeout(90_000);
    await page.goto(pg.path);
    await page.waitForLoadState('networkidle');
    await scrollThrough(page);
    const overflow = await page.evaluate(() => ({
      doc: document.documentElement.scrollWidth,
      body: document.body.scrollWidth,
      inner: window.innerWidth,
    }));
    expect(overflow.doc).toBeLessThanOrEqual(overflow.inner + 1);
    expect(overflow.body).toBeLessThanOrEqual(overflow.inner + 1);
    const mod = MODULES.find((m) => pg.key === m.slug);
    if (mod !== undefined) {
      const box = await page.getByTestId(mod.labRoot).evaluate((el) => {
        const r = el.getBoundingClientRect();
        return { left: r.left, right: r.right };
      });
      expect(box.left).toBeGreaterThanOrEqual(-1);
      expect(box.right).toBeLessThanOrEqual(MOBILE.width + 1);
    }
  });
}

test('Mobile: the drawer navigates across the eight modules', async ({ page }) => {
  await page.goto('./');
  const toggle = page.getByTestId('sidebar-toggle');
  await hydrated(toggle);
  await toggle.click();
  const drawer = page.getByRole('dialog');
  await expect(drawer.locator('[role="treeitem"]')).toHaveCount(8);
  await drawer.locator('[role="treeitem"][data-module-id="M6-SAMPLE"]').click();
  await expect(page).toHaveURL(/\/learn\/m6-sampling-kvcache\/?$/);
});

test('Mobile: the diagnostic can be completed by touch-sized controls and routes correctly', async ({ page }) => {
  await page.goto('diagnostic');
  const questions = loadDiagnostic();
  await hydrated(page.getByTestId('diagnostic-item').first());
  for (const q of questions) {
    const item = page.locator(`[data-testid="diagnostic-item"][data-item-id="${q.id}"]`);
    await item.locator(`input[type="radio"][name="diag-${q.id}"][value="${q.correctIndex}"]`).check();
  }
  await page.getByTestId('diagnostic-submit').scrollIntoViewIfNeeded();
  await page.getByTestId('diagnostic-submit').click();
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'capstone');
  await page.getByTestId('diagnostic-start-link').click();
  await expect(page).toHaveURL(/\/capstone\/?$/);
});

test('Mobile: an M5 case can be answered and the follow-up gate stays reachable', async ({ page }) => {
  await page.goto('learn/m5-training-bugzoo');
  const first = page.getByTestId('debug-case').first();
  await hydrated(first);
  await first.scrollIntoViewIfNeeded();
  const gate = first.getByTestId('prediction-gate');
  await gate.scrollIntoViewIfNeeded();
  await expect(gate.getByTestId('prediction-submit')).toBeVisible();
  const box = await gate.evaluate((el) => el.getBoundingClientRect().right);
  expect(box).toBeLessThanOrEqual(MOBILE.width + 1);
});
