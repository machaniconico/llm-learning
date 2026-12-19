import { expect, test, type Locator, type Page } from '@playwright/test';
import {
  DESKTOP,
  at,
  expectGateClosed,
  expectGateLocked,
  expectNoLeak,
  hydrated,
  leakNeedles,
  loadManifest,
  newProfile,
  submitPrediction,
  type Direction,
  type GateResult,
} from '../helpers/b-flow';

test.use({ viewport: DESKTOP });

const TEXT = '設定Bのほうが損失は大きくなると予想します。理由は、安定化の仕組みが減るためです。';

async function capture(
  page: Page,
  url: string,
  locators: readonly Locator[],
  choice: Direction,
): Promise<GateResult[]> {
  await page.goto(url);
  const out: GateResult[] = [];
  for (const gate of locators) {
    await hydrated(gate);
    await expectGateClosed(gate);
    out.push(await submitPrediction(gate, TEXT, choice));
  }
  return out;
}

const M4_IDS = ['m4-no-residual', 'm4-no-layernorm', 'm4-post-ln'];

function m4Gates(page: Page): Locator[] {
  return M4_IDS.map((id) => page.locator(`#stage-break [data-testid="prediction-gate"][data-experiment-id="${id}"]`));
}

function m5Gates(page: Page, ids: readonly string[]): Locator[] {
  return ids.map((id) => page.locator(`[data-testid="debug-case"][data-case-id="${id}"]`).getByTestId('prediction-gate'));
}

async function lockAndLeakRound(
  browser: Parameters<typeof newProfile>[0],
  url: string,
  gatesOf: (p: Page) => Locator[],
  first: readonly GateResult[],
): Promise<void> {
  const ctx = await newProfile(browser);
  try {
    const page = await ctx.newPage();
    await page.goto(url);
    const gates = gatesOf(page);
    for (const g of gates) {
      await hydrated(g);
      await expectGateClosed(g);
    }
    await expectNoLeak(page, leakNeedles(first));
    for (let i = 0; i < gates.length; i += 1) {
      const gate = at(gates, i, 'gate');
      const before = at(first, i, 'first result');
      // the other profile guessed b-greater; this one guesses the opposite, the result must not depend on it
      const r = await submitPrediction(gate, TEXT, 'a-greater');
      expect(r.experimentId).toBe(before.experimentId);
      expect(r.aValue).toBe(before.aValue);
      expect(r.bValue).toBe(before.bValue);
      expect(r.direction).toBe(before.direction);
      await expectGateLocked(page, gate, r);
      await expect(gate.getByTestId('experiment-result')).toHaveAttribute('data-predicted-at', String(r.predictedAt));
    }
  } finally {
    await ctx.close();
  }
}

test('AC-G-09 M4: three ablations are prediction-first with deterministic real results', async ({ page, browser }) => {
  test.setTimeout(180_000);
  const url = 'learn/m4-transformer-gpt';
  const first = await capture(page, url, m4Gates(page), 'b-greater');
  expect(first.map((r) => r.experimentId)).toEqual(M4_IDS);
  await lockAndLeakRound(browser, url, m4Gates, first);
});

test('AC-G-09 M5: eight follow-ups are prediction-first, results opaque until predicted', async ({ page, browser }) => {
  test.setTimeout(300_000);
  const slug = 'm5-training-bugzoo';
  const ids = loadManifest(slug).ladder.debug.caseIds;
  expect(ids).toHaveLength(8);
  const url = `learn/${slug}`;
  const first = await capture(page, url, m5Gates(page, ids), 'b-greater');
  expect(new Set(first.map((r) => r.experimentId)).size, 'eight distinct follow-up experiments').toBe(8);
  for (const id of ids) {
    const fb = page.locator(`[data-testid="debug-case"][data-case-id="${id}"]`).getByTestId('followup-feedback');
    await expect(fb).toHaveAttribute('data-correct', /^(true|false)$/);
  }
  await lockAndLeakRound(browser, url, (p) => m5Gates(p, ids), first);
});

test('AC-G-09 M5: case ids in the DOM are opaque and never name the cause', async ({ page }) => {
  const slug = 'm5-training-bugzoo';
  const ids = loadManifest(slug).ladder.debug.caseIds;
  await page.goto(`learn/${slug}`);
  const banned = [
    'lr', 'learning', 'rate', 'zero', 'grad', 'mask', 'causal', 'target', 'shift', 'softmax',
    'axis', 'position', 'positional', 'pos', 'leak', 'leakage', 'val', 'validation', 'warmup', 'warm', 'diverge', 'nan',
  ];
  const domIds = await page.evaluate(() => {
    const out: string[] = [];
    document
      .querySelectorAll('[data-testid="debug-case"], [data-testid="bugzoo-curve"]')
      .forEach((el) => out.push(el.getAttribute('data-case-id') ?? ''));
    return out;
  });
  const all = [...ids, ...domIds.filter((d) => d !== 'baseline')];
  expect(all.length).toBeGreaterThanOrEqual(8);
  for (const id of all) {
    const tokens = id.toLowerCase().split(/[^a-z0-9]+/);
    for (const t of tokens) expect(banned.includes(t), `case id ${id} names a cause through "${t}"`).toBe(false);
  }
  expect(new Set(domIds.filter((d) => d !== 'baseline')).size).toBe(8);
});

test('AC-CAP-01 gate: the capstone ablation is prediction-first and deterministic', async ({ page, browser }) => {
  const url = 'capstone';
  const gateOf = (p: Page): Locator[] => [p.getByTestId('prediction-gate')];
  await page.goto(url);
  const first = [await (async () => {
    const g = at(gateOf(page), 0);
    await hydrated(g);
    await expectGateClosed(g);
    return submitPrediction(g, TEXT, 'b-greater');
  })()];
  expect(first[0]?.experimentId).toBe('capstone-ablation');
  await lockAndLeakRound(browser, url, gateOf, first);
});
