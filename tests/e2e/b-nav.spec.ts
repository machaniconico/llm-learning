import { expect, test } from '@playwright/test';
import { DAG_EDGES, DESKTOP, MOBILE, MODULES, at, hydrated, loadNotation } from '../helpers/b-flow';
import { doDerive } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

const IDS = MODULES.map((m) => m.id);

test('D4: five trees hold the eight modules, only M3 has data-node-id', async ({ page }) => {
  await page.goto('./');
  const trees = page.locator('[role="tree"]');
  await expect(trees).toHaveCount(5);
  const expected: Record<string, string[]> = {
    'sidebar-tree': ['M3-ATTN'],
    'sidebar-tree-phase-0': ['M1-AUTOGRAD', 'M2-BPE'],
    'sidebar-tree-phase-2': ['M4-GPT', 'M5-TRAIN'],
    'sidebar-tree-phase-3': ['M6-SAMPLE'],
    'sidebar-tree-phase-4': ['M7-SCALE', 'M8-EVAL'],
  };
  for (const [testId, ids] of Object.entries(expected)) {
    const tree = page.getByTestId(testId);
    await expect(tree).toHaveAttribute('role', 'tree');
    const items = tree.locator('[role="treeitem"]');
    await expect(items).toHaveCount(ids.length);
    for (let i = 0; i < ids.length; i += 1) {
      await expect(items.nth(i)).toHaveAttribute('data-module-id', at(ids, i));
      await expect(items.nth(i)).toHaveAttribute('data-state-dot', 'not-started');
    }
  }
  await expect(page.locator('[role="treeitem"]')).toHaveCount(8);
  await expect(page.getByTestId('sidebar').locator('[data-node-id]')).toHaveCount(1);
  await expect(page.getByTestId('sidebar').locator('[data-node-id="M3-ATTN"]')).toHaveCount(1);
});

test('D4: arrow keys traverse M1 to M8 across trees and Enter navigates', async ({ page }) => {
  await page.goto('./');
  const first = page.locator('[role="treeitem"][data-module-id="M1-AUTOGRAD"]');
  await hydrated(first);
  await first.focus();
  const active = (): Promise<string | null> =>
    page.evaluate(() => document.activeElement?.closest('[data-module-id]')?.getAttribute('data-module-id') ?? null);
  const seen: (string | null)[] = [await active()];
  for (let i = 0; i < 7; i += 1) {
    await page.keyboard.press('ArrowDown');
    seen.push(await active());
  }
  expect(seen).toEqual(IDS);
  await page.keyboard.press('ArrowUp');
  expect(await active()).toBe('M7-SCALE');
  await page.keyboard.press('ArrowUp');
  await page.keyboard.press('ArrowUp');
  expect(await active()).toBe('M5-TRAIN');
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/\/learn\/m5-training-bugzoo\/?$/);
});

test('D5: fresh home keeps M3 resume, adds the diagnostic CTA and fits the viewport', async ({ page }) => {
  for (const vp of [DESKTOP, MOBILE]) {
    await page.setViewportSize(vp);
    await page.goto('./');
    await expect(page.getByTestId('resume-link')).toHaveAttribute('href', '/llm-learning/learn/m3-attention');
    await expect(page.getByTestId('diagnostic-cta')).toHaveAttribute('href', '/llm-learning/diagnostic');
    const fits = await page.evaluate(() => {
      const ids = ['concept-statement', 'resume-link', 'diagnostic-cta', 'dag-roadmap'];
      const boxes = ids.map((id) => document.querySelector(`[data-testid="${id}"]`)?.getBoundingClientRect() ?? null);
      return {
        noScroll: document.documentElement.scrollHeight <= window.innerHeight + 1,
        inside: boxes.every((b) => b !== null && b.top >= 0 && b.bottom <= window.innerHeight + 1),
      };
    });
    expect(fits.noScroll, `no page scroll at ${vp.width}`).toBe(true);
    expect(fits.inside, `all four elements inside the viewport at ${vp.width}`).toBe(true);
    const lines = await page.getByTestId('concept-statement').evaluate((el) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      return new Set(Array.from(range.getClientRects()).map((r) => Math.round(r.top / 4))).size;
    });
    expect(lines).toBeLessThanOrEqual(2);
  }
});

test('D1/D4: the roadmap shows eight nodes and nine prerequisite edges', async ({ page }) => {
  await page.goto('./');
  const road = page.getByTestId('dag-roadmap');
  await expect(road.locator('[data-module-id]')).toHaveCount(8);
  await expect(road.locator('[data-node-id]')).toHaveCount(1);
  for (const m of MODULES) {
    const node = road.locator(`[data-module-id="${m.id}"]`);
    const link = node.locator('xpath=self::a | .//a');
    await expect(link.first()).toHaveAttribute('href', `/llm-learning/learn/${m.slug}`);
  }
  const edges = await road
    .getByTestId('dag-edge')
    .evaluateAll((els) => els.map((e) => `${e.getAttribute('data-from')}>${e.getAttribute('data-to')}`));
  expect([...edges].sort()).toEqual(DAG_EDGES.map(([a, b]) => `${a}>${b}`).sort());
});

test('D5: resume-link follows the diagnostic start, then the latest in-progress module', async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto('diagnostic');
  const submit = page.getByTestId('diagnostic-submit');
  await hydrated(submit);
  await submit.click();
  const result = page.getByTestId('diagnostic-result');
  await expect(result).toHaveAttribute('data-start', 'M1-AUTOGRAD');
  await page.goto('./');
  await expect(page.getByTestId('resume-link')).toHaveAttribute('href', '/llm-learning/learn/m1-autograd');

  await page.goto('learn/m2-bpe');
  await doDerive(page, 'm2-bpe');
  await page.goto('./');
  await expect(page.getByTestId('resume-link')).toHaveAttribute('href', '/llm-learning/learn/m2-bpe');
  await expect(page.locator('[role="treeitem"][data-module-id="M2-BPE"]')).toHaveAttribute('data-state-dot', 'in-progress');

  await page.goto('learn/m1-autograd');
  await doDerive(page, 'm1-autograd');
  await page.goto('./');
  await expect(page.getByTestId('resume-link')).toHaveAttribute('href', '/llm-learning/learn/m1-autograd');
});

test('D3: /reference lists every 1B notation row and the inspector resolves the union', async ({ page }) => {
  const symbols = loadNotation('notation-1b');
  await page.goto('reference');
  const rows = page.getByTestId('reference-row-1b');
  await expect(rows).toHaveCount(symbols.length);
  const ids = await rows.evaluateAll((els) => els.map((e) => e.getAttribute('data-notation-id')));
  expect([...ids].sort()).toEqual(symbols.map((s) => s.id).sort());
  await expect(page.getByTestId('reference-row')).toHaveCount(loadNotation('notation').length);

  const known = new Set([...symbols.map((s) => s.id), ...loadNotation('notation').map((s) => s.id)]);
  for (const m of MODULES) {
    await page.goto(`learn/${m.slug}`);
    const used = await page.locator('button[data-notation-id]').evaluateAll((els) => els.map((e) => e.getAttribute('data-notation-id') ?? ''));
    expect(used.length, `${m.slug} uses notation buttons`).toBeGreaterThan(0);
    for (const id of used) expect(known.has(id), `${m.slug} notation id ${id} resolves`).toBe(true);
  }
  await page.goto('learn/m4-transformer-gpt');
  const url = page.url();
  const btn = page.locator('button[data-notation-id]').first();
  const id = (await btn.getAttribute('data-notation-id')) ?? '';
  const sym = [...symbols, ...loadNotation('notation')].find((s) => s.id === id);
  await hydrated(btn);
  await btn.click();
  const inspector = page.getByTestId('reference-inspector');
  await expect(inspector).toContainText(sym?.nameEn ?? '__missing__');
  await expect(inspector).toContainText(sym?.name ?? '__missing__');
  expect(page.url()).toBe(url);
});

test('D5: a fresh profile has no due review cards', async ({ page }) => {
  await page.goto('review');
  await expect(page.getByTestId('review-empty')).toBeVisible();
  await expect(page.getByTestId('review-card')).toHaveCount(0);
});
