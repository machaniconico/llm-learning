import { expect, test } from '@playwright/test';
import { ALL_PAGES, DESKTOP, MOBILE, NINE_NEW_PAGES, scrollThrough } from '../helpers/b-flow';
import { collectFindings, expectImagesLoaded, presetTheme } from '../helpers/b-flow-visual';

const SIZES = [
  { name: '1440', ...DESKTOP },
  { name: '390', ...MOBILE },
] as const;
const THEMES = ['light', 'dark'] as const;

for (const pg of ALL_PAGES) {
  for (const theme of THEMES) {
    for (const size of SIZES) {
      test(`V ${pg.key} ${theme} ${size.name}: anti-slop and layout rules hold and the screenshot is saved`, async ({ page }, testInfo) => {
        test.setTimeout(90_000);
        await page.setViewportSize({ width: size.width, height: size.height });
        await presetTheme(page, theme);
        await page.goto(pg.path);
        await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
        await page.waitForLoadState('networkidle');
        await scrollThrough(page);
        await expectImagesLoaded(page);
        await page.evaluate(() => document.fonts.ready);
        const findings = await collectFindings(page);
        expect(findings, `${pg.key} ${theme} ${size.name}`).toEqual([]);
        await page.evaluate(() => window.scrollTo(0, 0));
        await page.screenshot({
          path: `test-results/visual/${pg.key}-${theme}-${size.name}-${testInfo.project.name}.png`,
          fullPage: true,
        });
      });
    }
  }
}

test('V: the nine new pages keep the heading and code fonts of the design system', async ({ page }) => {
  test.setTimeout(120_000);
  await page.setViewportSize(DESKTOP);
  for (const pg of NINE_NEW_PAGES) {
    await page.goto(pg.path);
    const fonts = await page.evaluate(() => {
      const h1 = document.querySelector('h1');
      const code = document.querySelector('pre.astro-code, pre code');
      return {
        h1: h1 === null ? '' : getComputedStyle(h1).fontFamily,
        code: code === null ? null : getComputedStyle(code).fontFamily,
      };
    });
    expect(fonts.h1, `${pg.key} h1 font`).toContain('Space Grotesk');
    if (fonts.code !== null) expect(fonts.code, `${pg.key} code font`).toContain('JetBrains Mono');
  }
});

test('V: the theme toggle switches and persists across a reload', async ({ page }) => {
  await page.setViewportSize(DESKTOP);
  await page.goto('learn/m4-transformer-gpt');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await page.getByTestId('theme-toggle').click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});
