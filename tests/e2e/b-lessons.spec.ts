import { expect, test, type Page } from '@playwright/test';
import { z } from 'zod';
import {
  DESKTOP,
  MODULES,
  NEW_MODULES,
  hydrated,
  jsonContainsNumber,
  loadFixture,
  loadKey,
  loadManifest,
  loadQuiz,
  scrollThrough,
} from '../helpers/b-flow';
import { expectImagesLoaded } from '../helpers/b-flow-visual';

test.use({ viewport: DESKTOP });

const STAGES = ['stage-intuition', 'stage-derive', 'stage-lab', 'stage-implement', 'stage-break', 'stage-estimate-defend'];

/** X6 structure check, run in the page. Returns findings; empty means clean. */
async function mathFindings(page: Page): Promise<{ findings: string[]; displays: number }> {
  return page.evaluate(() => {
    const out: string[] = [];
    const jp = /[\u3040-\u30ff\u4e00-\u9fff]/;
    const plain = (el: Element): string => {
      const c = el.cloneNode(true) as Element;
      c.querySelectorAll('.katex, .katex-display').forEach((n) => n.remove());
      return (c.textContent ?? '').replace(/\s+/g, '');
    };
    const visible = (el: Element): boolean => {
      const r = el.getBoundingClientRect();
      return r.width > 0 && r.height > 0 && el.closest('details:not([open])') === null;
    };
    const flatten = (v: unknown, acc: number[]): void => {
      if (typeof v === 'number') acc.push(v);
      else if (Array.isArray(v)) v.forEach((x) => flatten(x, acc));
      else if (v !== null && typeof v === 'object') Object.values(v as Record<string, unknown>).forEach((x) => flatten(x, acc));
    };
    const displays = Array.from(document.querySelectorAll('.katex-display'));
    const ids = new Set<string>();
    for (const d of displays) {
      const block = d.closest('[data-testid="math-block"]');
      if (block === null) {
        out.push('display formula outside math-block');
        continue;
      }
      if (block.querySelectorAll('.katex-display').length !== 1) out.push('math-block holds more than one display formula');
      const mid = block.getAttribute('data-math-id') ?? '';
      if (mid === '' || ids.has(mid)) out.push(`math id missing or repeated: ${mid}`);
      ids.add(mid);
      const purpose = block.querySelector('[data-testid="math-purpose"]');
      if (purpose === null || !visible(purpose)) out.push(`${mid}: math-purpose missing or hidden`);
      else {
        const t = plain(purpose);
        if (t.length < 12 || !jp.test(t)) out.push(`${mid}: purpose too short or not Japanese`);
      }
      const steps = block.querySelector('[data-testid="math-steps"]');
      const lis = steps === null ? [] : Array.from(steps.querySelectorAll('li'));
      if (steps === null || !visible(steps) || lis.length < 2) out.push(`${mid}: math-steps needs 2 or more items`);
      for (const li of lis) {
        const t = plain(li);
        if (t.length < 8 || !jp.test(t)) out.push(`${mid}: a step is too short or not Japanese`);
      }
      const ex = block.querySelector('[data-testid="math-example"]');
      if (ex === null || !visible(ex)) {
        out.push(`${mid}: math-example missing or hidden`);
        continue;
      }
      if (!jp.test(ex.textContent ?? '')) out.push(`${mid}: example has no Japanese`);
      if ((ex.getAttribute('data-example-kind') ?? '') === '') out.push(`${mid}: example kind missing`);
      let result: unknown = null;
      try {
        JSON.parse(ex.getAttribute('data-example-inputs') ?? '');
        result = JSON.parse(ex.getAttribute('data-example-result') ?? '');
      } catch {
        out.push(`${mid}: example JSON is invalid`);
        continue;
      }
      const scalars: number[] = [];
      flatten(result, scalars);
      const cells = Array.from(ex.querySelectorAll('[data-testid="math-example-value"]'));
      if (cells.length !== scalars.length) out.push(`${mid}: ${cells.length} value cells for ${scalars.length} scalars`);
      cells.forEach((cell, i) => {
        const want = scalars[i];
        const attr = Number(cell.getAttribute('data-value'));
        if (want === undefined || !Number.isFinite(attr) || Math.abs(attr - want) > 1e-12 * Math.max(1, Math.abs(want))) {
          out.push(`${mid}: data-value differs from the result`);
        }
        const shown = (cell.textContent ?? '').trim();
        if (!/^-?[0-9][0-9,]*(\.[0-9]+)?$/.test(shown)) out.push(`${mid}: displayed value "${shown}" is not plain decimal`);
        else if (want !== undefined && Math.abs(Number(shown.replace(/,/g, '')) - want) > 6e-4 * Math.abs(want) + 1e-12) {
          out.push(`${mid}: displayed value "${shown}" is below 4 significant digits of ${want}`);
        }
      });
      if ((block.textContent ?? '').includes('\u2014')) out.push(`${mid}: em dash`);
    }
    return { findings: out, displays: displays.length };
  });
}

for (const mod of MODULES) {
  test(`AC-G-01/07 ${mod.slug}: spine, plain-language maths, lab, exercise and ladder structure`, async ({ page }) => {
    test.setTimeout(90_000);
    const manifest = loadManifest(mod.slug);
    expect(manifest.id).toBe(mod.id);
    await page.goto(`learn/${mod.slug}`);
    await scrollThrough(page);
    const h1 = (await page.locator('h1').first().innerText()).trim();
    expect(h1.includes(manifest.title) || h1.includes(manifest.titleEn), `h1 "${h1}" names the module`).toBe(true);

    const order = await page.evaluate((ids) => {
      const tops = ids.map((id) => document.getElementById(id)?.getBoundingClientRect().top ?? null);
      return tops.map((t, i) => (t === null ? `missing:${ids[i] ?? ''}` : 'ok')).concat(
        tops.every((t, i) => t !== null && (i === 0 || t >= (tops[i - 1] ?? 0))) ? [] : ['out-of-order'],
      );
    }, STAGES);
    expect(order.filter((x) => x !== 'ok')).toEqual([]);

    await expect(page.locator('#stage-derive .katex-display').first()).toBeVisible();
    await expect(page.locator('.katex-error')).toHaveCount(0);
    const math = await mathFindings(page);
    expect(math.displays).toBeGreaterThanOrEqual(3);
    expect(math.findings).toEqual([]);

    const lab = page.locator(`#stage-lab [data-testid="${mod.labRoot}"]`);
    await expect(lab).toHaveCount(1);
    await expect(page.getByTestId('micro-mission')).toHaveAttribute('data-total-steps', '3');
    await expect(page.locator('#stage-implement').getByTestId('python-exercise')).toHaveCount(1);
    const tabs = await page.getByTestId('python-exercise').getByRole('tab').allInnerTexts();
    expect(tabs.map((t) => t.trim())).toEqual(['Pure NumPy/PyTorch', 'Production', 'Kernel Intuition']);
    expect(await page.locator('#stage-break [data-testid="paper-lineage"] li').count()).toBeGreaterThanOrEqual(2);
    const lineage = await page.locator('[data-testid="paper-lineage"] li').allInnerTexts();
    for (const li of lineage) expect(/§|Eq\.|式/.test(li), `lineage item "${li}" cites a section or equation`).toBe(true);

    const ladder = manifest.ladder;
    const caseIds = await page.getByTestId('debug-case').evaluateAll((els) => els.map((e) => e.getAttribute('data-case-id')));
    expect(caseIds).toEqual(ladder.debug.caseIds);
    expect(await page.getByTestId('quiz-item').count()).toBe(loadQuiz(mod.slug).items.length);
    expect(loadKey(mod.slug).estimate.drills.map((d) => d.id)).toEqual(ladder.estimate.drillIds);
    if (mod.slug !== 'm3-attention') {
      const drills = await page.getByTestId('estimate-drill').evaluateAll((els) => els.map((e) => e.getAttribute('data-drill-id')));
      expect(drills).toEqual(ladder.estimate.drillIds);
      const prompts = await page.getByTestId('defend-prompt').evaluateAll((els) => els.map((e) => e.getAttribute('data-prompt-id')));
      expect(prompts).toEqual(ladder.defend.promptIds);
    }
  });
}

const diagramSchema = z.array(z.number().finite()).min(1);

for (const mod of NEW_MODULES) {
  test(`B ${mod.slug}: Stage A vignette and live diagrams in Stages B, C and E`, async ({ page }) => {
    test.setTimeout(90_000);
    await page.goto(`learn/${mod.slug}`);
    await scrollThrough(page);
    const fig = page.locator('#stage-intuition figure[data-figure-id]').first();
    await expect(fig).toBeVisible();
    const img = fig.locator('img');
    expect(await img.getAttribute('src')).toMatch(/^\/llm-learning\//);
    expect(await img.getAttribute('alt')).toMatch(/[\u3040-\u30ff\u4e00-\u9fff]/);
    expect((await fig.locator('figcaption').innerText()).trim().length).toBeGreaterThan(0);
    expect(await fig.locator('[data-figure-label]').count()).toBeGreaterThanOrEqual(1);
    await expectImagesLoaded(page);

    for (const stage of ['stage-derive', 'stage-lab', 'stage-break']) {
      const diagrams = page.locator(`#${stage} [data-testid="live-diagram"]`);
      const n = await diagrams.count();
      expect(n, `${stage} holds a live diagram`).toBeGreaterThanOrEqual(1);
      for (let i = 0; i < n; i += 1) {
        const d = diagrams.nth(i);
        const info = await d.evaluate((el) => {
          const labelledBy = el.getAttribute('aria-labelledby');
          const named = el.getAttribute('aria-label') ?? (labelledBy === null ? '' : (document.getElementById(labelledBy)?.textContent ?? ''));
          return {
            id: el.getAttribute('data-diagram-id') ?? '',
            source: el.getAttribute('data-source') ?? '',
            fixture: el.getAttribute('data-fixture') ?? '',
            plotted: el.getAttribute('data-plotted') ?? '',
            name: named.trim(),
            caption: (el.querySelector('figcaption')?.textContent ?? '').trim(),
            graphic: el.querySelector('svg, canvas') !== null,
            hasImg: el.querySelector('img') !== null,
          };
        });
        expect(info.id, `${stage} diagram id`).not.toBe('');
        expect(['numerics', 'fixture']).toContain(info.source);
        expect(info.name.length, `${info.id} has an accessible name`).toBeGreaterThan(0);
        expect(info.caption, `${info.id} has a Japanese caption`).toMatch(/[\u3040-\u30ff\u4e00-\u9fff]/);
        expect(info.graphic && !info.hasImg, `${info.id} is drawn, not an image`).toBe(true);
        const plotted = diagramSchema.parse(JSON.parse(info.plotted) as unknown);
        if (info.source === 'fixture') {
          expect(info.fixture, `${info.id} names its fixture`).not.toBe('');
          const fx = loadFixture(info.fixture);
          for (const v of plotted) expect(jsonContainsNumber(fx, v, 1e-9), `${info.id}: ${v} comes from ${info.fixture}`).toBe(true);
        }
      }
    }
  });
}

test('B: every new page shows its own vignette, ids are distinct', async ({ page }) => {
  test.setTimeout(120_000);
  const seen: string[] = [];
  for (const slug of [...NEW_MODULES.map((m) => `learn/${m.slug}`), 'learn/m3-attention', 'capstone']) {
    await page.goto(slug);
    const fig = page.locator('figure[data-figure-id]').first();
    await expect(fig).toBeAttached();
    seen.push((await fig.getAttribute('data-figure-id')) ?? '');
    await expect(fig.locator('[data-figure-label]').first()).toBeAttached();
  }
  expect(seen.every((s) => s !== '')).toBe(true);
  expect(new Set(seen).size).toBe(seen.length);
});

test('X6: the capstone page explains every display formula in plain language', async ({ page }) => {
  await page.goto('capstone');
  await expect(page.locator('.katex-error')).toHaveCount(0);
  const math = await mathFindings(page);
  expect(math.findings).toEqual([]);
});

test('AC-G-01: the six-step context rail follows the reader on a new module page', async ({ page }) => {
  await page.goto('learn/m6-sampling-kvcache');
  const rail = page.getByTestId('stage-indicator');
  await hydrated(rail);
  await expect(rail.locator('[data-stage]')).toHaveCount(6);
  await page.locator('#stage-lab').scrollIntoViewIfNeeded();
  await expect(rail.locator('[data-stage="lab"]')).toHaveAttribute('aria-current', 'step');
});
