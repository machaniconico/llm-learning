import { expect, test, type Page } from '@playwright/test';
import { DESKTOP, closeTo, hydrated, jsonContainsNumber, loadFixture, numAttr, typeInto } from '../helpers/b-flow';
import { completeMission } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

// ---------- M5 ----------

test('AC-M5: the Bug Zoo plots eight cases plus the baseline from the real fixture', async ({ page }) => {
  const fixture = loadFixture('m5-training-bugzoo');
  await page.goto('learn/m5-training-bugzoo');
  const curves = page.getByTestId('bugzoo-curve');
  await hydrated(curves.first());
  await expect(curves).toHaveCount(9);
  await expect(page.locator('[data-testid="bugzoo-curve"][data-case-id="baseline"]')).toHaveCount(1);
  const n = await curves.count();
  for (let i = 0; i < n; i += 1) {
    const c = curves.nth(i);
    const id = await c.getAttribute('data-case-id');
    const steps = await numAttr(c, 'data-steps');
    expect(Number.isInteger(steps) && steps > 0, `${id} steps`).toBe(true);
    const final = await numAttr(c, 'data-final-loss');
    expect(jsonContainsNumber(fixture, final, 1e-9), `${id} final loss ${final} is a stored value`).toBe(true);
  }
  const ids = await page
    .locator('[data-testid="debug-case"]')
    .evaluateAll((els) => els.map((e) => e.getAttribute('data-case-id')));
  const curveIds = await curves.evaluateAll((els) => els.map((e) => e.getAttribute('data-case-id')).filter((x) => x !== 'baseline'));
  expect([...curveIds].sort()).toEqual([...ids].sort());
});

test('AC-M5: the lab mission completes with real actions', async ({ page }) => {
  await page.goto('learn/m5-training-bugzoo');
  await completeMission(page, 'm5-training-bugzoo');
});

// ---------- M7 ----------

test('AC-M7-02: the calculator reproduces 6ND = 5.88e21 and about 13,088 GPU hours, then follows its inputs', async ({ page }) => {
  await page.goto('learn/m7-scaling-estimation');
  const flops = page.getByTestId('scaling-flops');
  const hours = page.getByTestId('scaling-gpu-hours');
  await hydrated(flops);
  expect(closeTo(await numAttr(flops, 'data-value'), 5.88e21, 1e-12)).toBe(true);
  expect(Math.abs((await numAttr(hours, 'data-value')) - 13087.6)).toBeLessThan(1);
  await expect(hours).toHaveText(/13,?088/);

  const n = 13_000_000_000;
  const d = 260_000_000_000;
  await typeInto(page.getByTestId('scaling-params'), String(n));
  await typeInto(page.getByTestId('scaling-tokens'), String(d));
  await typeInto(page.getByTestId('scaling-peak-tflops'), '400');
  await typeInto(page.getByTestId('scaling-utilization'), '50');
  const wantFlops = 6 * n * d;
  const wantHours = wantFlops / (400e12 * 0.5) / 3600;
  await expect.poll(async () => closeTo(await numAttr(flops, 'data-value'), wantFlops, 1e-12)).toBe(true);
  await expect.poll(async () => closeTo(await numAttr(hours, 'data-value'), wantHours, 1e-9)).toBe(true);
});

test('AC-M7-04: the fitted exponent equals the least squares slope of the plotted real runs', async ({ page }) => {
  const fixture = loadFixture('m7-scaling-estimation');
  await page.goto('learn/m7-scaling-estimation');
  const points = page.getByTestId('scaling-point');
  await hydrated(points.first());
  const count = await points.count();
  expect(count, 'at least 3 real runs').toBeGreaterThanOrEqual(3);
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < count; i += 1) {
    const x = await numAttr(points.nth(i), 'data-x');
    const y = await numAttr(points.nth(i), 'data-y');
    expect(jsonContainsNumber(fixture, x, 1e-9), `x ${x} is stored`).toBe(true);
    expect(jsonContainsNumber(fixture, y, 1e-9), `y ${y} is stored`).toBe(true);
    xs.push(Math.log(x));
    ys.push(Math.log(y));
  }
  await expect(page.getByTestId('scaling-exponent')).toHaveCount(0);
  await page.getByTestId('scaling-fit-run').click();
  const mx = xs.reduce((a, b) => a + b, 0) / count;
  const my = ys.reduce((a, b) => a + b, 0) / count;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < count; i += 1) {
    sxy += ((xs[i] ?? 0) - mx) * ((ys[i] ?? 0) - my);
    sxx += ((xs[i] ?? 0) - mx) ** 2;
  }
  const slope = sxy / sxx;
  await expect(page.getByTestId('scaling-exponent')).toBeVisible();
  expect(Math.abs((await numAttr(page.getByTestId('scaling-exponent'), 'data-value')) - slope)).toBeLessThan(1e-9);
});

test('AC-M7: the lab mission completes with real actions', async ({ page }) => {
  await page.goto('learn/m7-scaling-estimation');
  await completeMission(page, 'm7-scaling-estimation');
});

// ---------- M8 ----------

test('AC-M8-01: SE equals sqrt(p(1-p)/n) and shows 0.0179 for n=500, p=0.8', async ({ page }) => {
  await page.goto('learn/m8-eval-statistics');
  const se = page.getByTestId('stats-se');
  await hydrated(se);
  expect(Math.abs((await numAttr(se, 'data-value')) - Math.sqrt((0.8 * 0.2) / 500))).toBeLessThan(1e-12);
  await expect(se).toContainText('0.0179');
  await typeInto(page.getByTestId('stats-n'), '1000');
  await typeInto(page.getByTestId('stats-p'), '0.5');
  const want = Math.sqrt((0.5 * 0.5) / 1000);
  await expect.poll(async () => Math.abs((await numAttr(se, 'data-value')) - want)).toBeLessThan(1e-12);
  await expect(se).toContainText(want.toFixed(4));
});

test('AC-M8-04: the power calculator gives about 6,300 per group and the stored integer', async ({ page }) => {
  const fixture = loadFixture('m8-eval-statistics');
  await page.goto('learn/m8-eval-statistics');
  const out = page.getByTestId('power-n-per-group');
  await hydrated(out);
  const n = await numAttr(out, 'data-value');
  expect(Number.isInteger(n)).toBe(true);
  expect(n).toBeGreaterThanOrEqual(6300 * 0.95);
  expect(n).toBeLessThanOrEqual(6300 * 1.05);
  expect(jsonContainsNumber(fixture, n, 0), 'the integer is stored in the fixture').toBe(true);
  await typeInto(page.getByTestId('power-diff'), '0.04');
  await expect.poll(async () => numAttr(out, 'data-value')).toBeLessThan(n / 2);
});

test('AC-M8-02/03: bootstrap coverage is in [0.93, 0.97] and repeats exactly; paired is significant, unpaired is not', async ({ page }) => {
  const fixture = loadFixture('m8-eval-statistics');
  await page.goto('learn/m8-eval-statistics');
  await hydrated(page.getByTestId('bootstrap-run'));
  await expect(page.getByTestId('bootstrap-simulations')).toHaveAttribute('data-value', '2000');
  const runs: number[] = [];
  for (let i = 0; i < 2; i += 1) {
    await page.getByTestId('bootstrap-run').click();
    await expect(page.getByTestId('bootstrap-status')).toHaveAttribute('data-state', 'done', { timeout: 60_000 });
    runs.push(await numAttr(page.getByTestId('bootstrap-coverage'), 'data-value'));
  }
  const first = runs[0] ?? Number.NaN;
  expect(first).toBeGreaterThanOrEqual(0.93);
  expect(first).toBeLessThanOrEqual(0.97);
  expect(runs[1]).toBe(first);
  expect(jsonContainsNumber(fixture, first, 1e-12), 'coverage is stored in the fixture').toBe(true);

  await page.getByTestId('compare-run').click();
  const unpaired = page.getByTestId('unpaired-result');
  const paired = page.getByTestId('paired-result');
  await expect(unpaired).toHaveAttribute('data-significant', 'false');
  await expect(paired).toHaveAttribute('data-significant', 'true');
  for (const el of [unpaired, paired]) {
    const stat = await numAttr(el, 'data-statistic');
    expect(jsonContainsNumber(fixture, stat, 1e-10), `statistic ${stat} is stored`).toBe(true);
  }
});

test('AC-M8: the lab mission completes with real actions', async ({ page }) => {
  await page.goto('learn/m8-eval-statistics');
  await completeMission(page, 'm8-eval-statistics');
});

// ---------- fixture fetch failure ----------

const FIXTURE_ROUTE = '**/llm-learning/fixtures/**';

interface FailureCase {
  slug: string;
  fixtureBacked: string;
  trigger?: (page: Page, timeout: number) => Promise<void>;
}

const FAILURES: FailureCase[] = [
  { slug: 'm1-autograd', fixtureBacked: 'graph-node' },
  { slug: 'm5-training-bugzoo', fixtureBacked: 'bugzoo-curve' },
  { slug: 'm7-scaling-estimation', fixtureBacked: 'scaling-point' },
  {
    slug: 'm8-eval-statistics',
    fixtureBacked: 'paired-result',
    trigger: async (page, timeout) => {
      await page.getByTestId('compare-run').click({ timeout });
    },
  },
];

for (const f of FAILURES) {
  test(`L ${f.slug}: a failed fixture fetch shows a reason and retry, never a fabricated result`, async ({ page }) => {
    await page.route(FIXTURE_ROUTE, (route) => route.abort());
    await page.goto(`learn/${f.slug}`);
    const error = page.getByTestId('lab-fixture-error');
    await expect(error).toBeVisible({ timeout: 30_000 });
    expect((await error.innerText()).trim().length).toBeGreaterThan(0);
    if (f.trigger !== undefined) await f.trigger(page, 2_000).catch(() => undefined);
    await expect(page.getByTestId(f.fixtureBacked)).toHaveCount(0);

    await page.unroute(FIXTURE_ROUTE);
    await page.getByTestId('lab-fixture-retry').click();
    await expect(error).toHaveCount(0, { timeout: 30_000 });
    if (f.trigger !== undefined) await f.trigger(page, 15_000);
    await expect(page.getByTestId(f.fixtureBacked).first()).toBeVisible();
  });
}
