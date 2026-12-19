import { expect, test } from '@playwright/test';
import { ALL_PAGES, DESKTOP, loadFixture, scrollThrough } from '../helpers/b-flow';

test.use({ viewport: DESKTOP });

const ROOT_LITERAL =
  /(?:["'(]|&quot;)\/(?:fixtures|runner|diagnostic|capstone|learn|review|reference|progress|figures)(?:\/|\b)/;
const ROOT_ATTR = /\b(?:href|src|action|poster|srcset|component-url|renderer-url|before-hydration-url)=["']\/(?!llm-learning\/)/;
const ROOT_CSS_URL = /url\(\s*["']?\/(?!llm-learning\/)/;

for (const pg of ALL_PAGES) {
  test(`E/R: ${pg.key} loads with no external, root-absolute or failing request`, async ({ page }) => {
    test.setTimeout(90_000);
    const requests: string[] = [];
    const bad: string[] = [];
    const errors: string[] = [];
    page.on('request', (r) => requests.push(r.url()));
    page.on('response', (r) => {
      if (r.status() >= 400 && !r.url().endsWith('/favicon.ico')) bad.push(`${r.status()} ${r.url()}`);
    });
    page.on('pageerror', (e) => errors.push(e.message));

    const res = await page.goto(pg.path);
    expect(res?.status()).toBe(200);
    await page.waitForLoadState('networkidle');
    await scrollThrough(page);
    await page.waitForLoadState('networkidle');

    const origin = new URL(page.url()).origin;
    for (const url of requests) {
      const u = new URL(url);
      if (u.protocol === 'data:' || u.protocol === 'blob:' || u.pathname === '/favicon.ico') continue;
      expect(u.origin, `external request ${url}`).toBe(origin);
      expect(u.pathname.startsWith('/llm-learning/'), `request outside base ${url}`).toBe(true);
    }
    expect(bad, 'no response with status 400 or above').toEqual([]);
    expect(errors, 'no uncaught page error').toEqual([]);
    expect((await page.locator('h1').first().innerText()).trim().length).toBeGreaterThan(0);
    await expect(page.locator('.katex-error')).toHaveCount(0);

    const raw = await (await page.request.get(pg.path)).text();
    expect(ROOT_ATTR.test(raw), 'raw HTML has a root-absolute href/src/action/srcset').toBe(false);
    expect(ROOT_CSS_URL.test(raw), 'raw HTML has a root-absolute CSS url()').toBe(false);
    expect(ROOT_LITERAL.test(raw), 'raw HTML has a root-absolute route or fixture literal').toBe(false);

    const domBad = await page.evaluate(() => {
      const names = ['href', 'src', 'action', 'poster', 'srcset', 'data-href', 'component-url', 'renderer-url'];
      const found: string[] = [];
      document.querySelectorAll('*').forEach((el) => {
        for (const n of names) {
          const v = el.getAttribute(n);
          if (v !== null && v.startsWith('/') && !v.startsWith('/llm-learning/')) found.push(`${n}=${v}`);
        }
      });
      return found;
    });
    expect(domBad, 'DOM has root-absolute references').toEqual([]);
  });
}

test('E: lab fixtures are served under the base path and equal the generator output', async ({ page }) => {
  for (const slug of ['m1-autograd', 'm5-training-bugzoo', 'm7-scaling-estimation', 'm8-eval-statistics']) {
    const res = await page.request.get(`fixtures/${slug}.json`);
    expect(res.status(), `${slug} public mirror`).toBe(200);
    expect(JSON.parse(await res.text()) as unknown).toEqual(loadFixture(slug));
  }
  const root = await page.request.get('/fixtures/m1-autograd.json', { failOnStatusCode: false });
  expect(root.status(), 'root-absolute fixture path must not exist').toBeGreaterThanOrEqual(400);
});
