import { expect, test, type Page } from '@playwright/test';
import { DESKTOP, hydrated, jsonContainsNumber, numAttr, readTable, submitPrediction, typeInto } from '../helpers/b-flow';
import { CAPSTONE_DEFENCE, fillCapstone, validCapstone, type CapstoneInputs } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

async function submissions(page: Page): Promise<Record<string, unknown>[]> {
  return readTable(page, 'capstoneSubmissions');
}

async function expectRejected(page: Page, errors: string[]): Promise<void> {
  await page.getByTestId('capstone-submit').click();
  for (const e of errors) {
    const el = page.getByTestId(`capstone-error-${e}`);
    await expect(el, `error for ${e}`).toBeVisible();
    expect((await el.innerText()).trim().length).toBeGreaterThan(0);
  }
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'none');
  expect(await submissions(page), 'nothing is stored').toHaveLength(0);
}

async function changeAndRestore(page: Page, testId: string, bad: string, good: string, errors: string[]): Promise<void> {
  const field = page.getByTestId(testId);
  await field.fill(bad);
  await expectRejected(page, errors);
  expect(await field.inputValue(), 'the draft is kept').toBe(bad);
  await field.fill(good);
}

test('AC-CAP-03: an empty report shows field errors for every required part and stores nothing', async ({ page }) => {
  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));
  await expectRejected(page, [
    'loss-curve',
    'ablation',
    'estimate',
    'measurement',
    'assumption',
    'defend-1',
    'defend-2',
    'defend-3',
    'defend-4',
    'defend-5',
  ]);
});

test('AC-CAP-01/02/03: invalid fields are refused one by one, then the valid report is stored', async ({ page }) => {
  test.setTimeout(120_000);
  const inputs = validCapstone();
  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));

  await fillCapstone(page, inputs, false);
  await expectRejected(page, ['ablation']);
  const gate = page.getByTestId('prediction-gate');
  const revealed = await submitPrediction(gate, '除去した側の損失が大きくなると予想します。', 'b-greater');

  const lossGood = inputs.lossPoints.map(String).join(', ');
  await changeAndRestore(page, 'capstone-loss-curve', String(inputs.lossPoints[0] ?? 1), lossGood, ['loss-curve']);
  await changeAndRestore(page, 'capstone-loss-curve', `${lossGood}, NaN`, lossGood, ['loss-curve']);
  await changeAndRestore(page, 'capstone-loss-curve', `${lossGood}, abc`, lossGood, ['loss-curve']);
  await changeAndRestore(page, 'capstone-estimate', '0', inputs.estimate, ['estimate']);
  await changeAndRestore(page, 'capstone-estimate', '-3', inputs.estimate, ['estimate']);
  await changeAndRestore(page, 'capstone-measurement', '0', inputs.measurement, ['measurement']);
  await changeAndRestore(page, 'capstone-measurement', '-2', inputs.measurement, ['measurement']);
  await changeAndRestore(page, 'capstone-measurement-unit', 'seconds', inputs.measurementUnit, ['unit']);
  await changeAndRestore(page, 'capstone-assumption', '   ', inputs.assumption, ['assumption']);

  // ratio exactly 1.5 does not need a cause, 1.5000001 does, whitespace is empty
  await expect(page.getByTestId('capstone-ratio')).toHaveAttribute('data-value', '1.5');
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'false');
  await page.getByTestId('capstone-estimate').fill('12.000001');
  await expect.poll(async () => numAttr(page.getByTestId('capstone-ratio'), 'data-value')).toBeCloseTo(1.50000013, 7);
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'true');
  await page.getByTestId('capstone-cause').fill('   ');
  await expectRejected(page, ['cause']);
  await page.getByTestId('capstone-estimate').fill('8');
  await page.getByTestId('capstone-measurement').fill('12');
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'false');
  await page.getByTestId('capstone-estimate').fill('2');
  await page.getByTestId('capstone-measurement').fill('3.1');
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'true');
  await page.getByTestId('capstone-cause').fill('推論時の通信待ちを見積りに入れていなかったため。');
  await page.getByTestId('capstone-estimate').fill(inputs.estimate);
  await page.getByTestId('capstone-measurement').fill(inputs.measurement);
  await page.getByTestId('capstone-cause').fill('');

  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect(page.getByTestId('defend-model-diff')).toHaveCount(5);
  await expect.poll(async () => (await submissions(page)).length).toBe(1);

  const row = (await submissions(page))[0];
  const report = row?.['report'];
  expect(report !== null && typeof report === 'object').toBe(true);
  for (const n of inputs.lossPoints) expect(jsonContainsNumber(report, n, 0), `loss point ${n}`).toBe(true);
  expect(jsonContainsNumber(report, 12, 0)).toBe(true);
  expect(jsonContainsNumber(report, 8, 0)).toBe(true);
  expect(jsonContainsNumber(report, revealed.predictedAt, 0)).toBe(true);
  expect(jsonContainsNumber(report, revealed.revealedAt, 0)).toBe(true);
  const text = JSON.stringify(report);
  expect(text.includes(inputs.assumption)).toBe(true);
  for (const d of CAPSTONE_DEFENCE) expect(text.includes(d), 'defence text is stored').toBe(true);
  expect(revealed.predictedAt).toBeLessThanOrEqual(revealed.revealedAt);

  await page.reload();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
});

test('AC-CAP-03: a prompt whose rubric item is not self-rated is refused and only that prompt reports an error', async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));
  await fillCapstone(page, validCapstone(), true, 2);
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-error-defend-3')).toBeVisible();
  for (const n of [1, 2, 4, 5]) await expect(page.getByTestId(`capstone-error-defend-${n}`)).toHaveCount(0);
  expect(await submissions(page)).toHaveLength(0);
  await page
    .getByTestId('defend-prompt')
    .nth(2)
    .getByTestId('rubric-item')
    .first()
    .locator('input[type="radio"][value="2"]')
    .check();
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
});

test('AC-CAP-02: a ratio above 1.5 in either direction needs a cause and accepts one', async ({ page }) => {
  test.setTimeout(120_000);
  const inputs: CapstoneInputs = { ...validCapstone(), estimate: '2', measurement: '3.1', cause: '' };
  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));
  await fillCapstone(page, inputs, true);
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'true');
  await expectRejected(page, ['cause']);
  await typeInto(page.getByTestId('capstone-cause'), '計測側にデータ読み込みの待ち時間が含まれていたため。');
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect.poll(async () => (await submissions(page)).length).toBe(1);
});
