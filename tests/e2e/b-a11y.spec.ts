import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';
import { ALL_PAGES, DESKTOP, MOBILE, hydrated, scrollThrough } from '../helpers/b-flow';
import { presetTheme } from '../helpers/b-flow-visual';

async function seriousViolations(page: Page): Promise<string[]> {
  const result = await new AxeBuilder({ page }).analyze();
  return result.violations
    .filter((v) => v.impact === 'critical' || v.impact === 'serious')
    .map((v) => `${v.impact ?? ''} ${v.id}: ${v.nodes
      .slice(0, 3)
      .map((n) => n.target.join(' '))
      .join(' | ')}`);
}

const COMBOS = [
  { theme: 'light', size: DESKTOP, name: '1440' },
  { theme: 'dark', size: MOBILE, name: '390' },
] as const;

for (const pg of ALL_PAGES) {
  for (const combo of COMBOS) {
    test(`A11y ${pg.key} ${combo.theme} ${combo.name}: axe Critical and Serious are 0`, async ({ page }) => {
      test.setTimeout(90_000);
      await page.setViewportSize(combo.size);
      await presetTheme(page, combo.theme);
      await page.goto(pg.path);
      await page.waitForLoadState('networkidle');
      await scrollThrough(page);
      await page.waitForLoadState('networkidle');
      expect(await seriousViolations(page)).toEqual([]);
    });
  }
}

test('A11y: the M1 3D view in its fallback state has no Critical or Serious violation', async ({ page }) => {
  await page.setViewportSize(DESKTOP);
  await page.addInitScript(() => {
    (window as unknown as { __forceCanvasNull?: boolean }).__forceCanvasNull = true;
  });
  await page.goto('learn/m1-autograd');
  await hydrated(page.getByTestId('surface-3d'));
  await expect(page.getByTestId('surface-3d')).toHaveAttribute('data-state', 'fallback');
  expect(await seriousViolations(page)).toEqual([]);
});

test('A11y: results after interaction stay clean (diagnostic result, capstone errors)', async ({ page }) => {
  await page.setViewportSize(DESKTOP);
  await page.goto('diagnostic');
  await hydrated(page.getByTestId('diagnostic-submit'));
  await page.getByTestId('diagnostic-submit').click();
  await expect(page.getByTestId('diagnostic-result')).toBeVisible();
  expect(await seriousViolations(page)).toEqual([]);

  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-error-loss-curve')).toBeVisible();
  expect(await seriousViolations(page)).toEqual([]);
});

test('A11y: the mobile drawer lists the eight modules and keeps the page free of violations', async ({ page }) => {
  await page.setViewportSize(MOBILE);
  await page.goto('./');
  const toggle = page.getByTestId('sidebar-toggle');
  await hydrated(toggle);
  await toggle.click();
  const drawer = page.getByRole('dialog');
  await expect(drawer).toBeVisible();
  await expect(drawer.locator('[role="treeitem"]')).toHaveCount(8);
  expect(await seriousViolations(page)).toEqual([]);
});
