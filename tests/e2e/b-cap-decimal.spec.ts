import { expect, test, type Page } from '@playwright/test';
import { DESKTOP, hydrated, jsonContainsNumber, numAttr, readTable } from '../helpers/b-flow';
import { fillCapstone, validCapstone, type CapstoneInputs } from '../helpers/b-flow-ladder';

// CAP-02a: the required state, the schema and the displayed ratio all derive from one exact decimal comparison.
// A cause is required if and only if 2 * hi > 3 * lo on the canonical decimals the learner typed.
// Contract: .omc/r3-1b/cap-clarification.md and .omc/r3-1b/flow-contracts.md section 9.

test.use({ viewport: DESKTOP });

async function submissions(page: Page): Promise<Record<string, unknown>[]> {
  return readTable(page, 'capstoneSubmissions');
}

async function openFilled(page: Page, estimate: string, measurement: string): Promise<CapstoneInputs> {
  const inputs: CapstoneInputs = { ...validCapstone(), estimate, measurement, cause: '' };
  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));
  await fillCapstone(page, inputs, true);
  return inputs;
}

async function setPair(page: Page, estimate: string, measurement: string): Promise<void> {
  await page.getByTestId('capstone-estimate').fill(estimate);
  await page.getByTestId('capstone-measurement').fill(measurement);
}

async function expectExactlyOneAndHalf(page: Page): Promise<void> {
  const ratio = page.getByTestId('capstone-ratio');
  await expect(ratio).toHaveAttribute('data-value', '1.5');
  await expect(ratio).toHaveText(/^\s*1\.5 倍\s*$/);
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'false');
}

test('CAP-02a: 1.05 against 0.7 is exactly 1.5, needs no cause, and is stored', async ({ page }) => {
  test.setTimeout(120_000);
  const inputs = await openFilled(page, '1.05', '0.7');
  await expectExactlyOneAndHalf(page);

  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect(page.getByTestId('capstone-error-cause')).toHaveCount(0);
  await expect.poll(async () => (await submissions(page)).length).toBe(1);

  const report = (await submissions(page))[0]?.['report'];
  expect(report !== null && typeof report === 'object').toBe(true);
  expect(jsonContainsNumber(report, 1.05, 0), 'estimate is stored as typed').toBe(true);
  expect(jsonContainsNumber(report, 0.7, 0), 'measurement is stored as typed').toBe(true);
  expect(JSON.stringify(report).includes(inputs.assumption)).toBe(true);

  await page.reload();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  expect(await submissions(page), 'the stored row survives the reload').toHaveLength(1);
});

test('CAP-02a: 0.7 against 1.05 is exactly 1.5 in the other direction and is stored', async ({ page }) => {
  test.setTimeout(120_000);
  await openFilled(page, '0.7', '1.05');
  await expectExactlyOneAndHalf(page);

  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect(page.getByTestId('capstone-error-cause')).toHaveCount(0);
  await expect.poll(async () => (await submissions(page)).length).toBe(1);

  const report = (await submissions(page))[0]?.['report'];
  expect(jsonContainsNumber(report, 1.05, 0)).toBe(true);
  expect(jsonContainsNumber(report, 0.7, 0)).toBe(true);

  await page.reload();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  expect(await submissions(page)).toHaveLength(1);
});

test('CAP-02a: a hair above 1.5 requires a cause, shows a ratio above 1.5, and refuses a blank submit', async ({ page }) => {
  test.setTimeout(120_000);
  await openFilled(page, '1.0500000000000003', '0.7');

  const ratio = page.getByTestId('capstone-ratio');
  const cause = page.getByTestId('capstone-cause');
  await expect(cause).toHaveAttribute('data-required', 'true');
  await expect.poll(async () => numAttr(ratio, 'data-value')).toBeGreaterThan(1.5);

  await page.getByTestId('capstone-submit').click();
  const error = page.getByTestId('capstone-error-cause');
  await expect(error).toBeVisible();
  expect((await error.innerText()).trim().length).toBeGreaterThan(0);
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'none');
  expect(await submissions(page), 'nothing is stored').toHaveLength(0);
  expect(await page.getByTestId('capstone-estimate').inputValue(), 'the draft is kept').toBe('1.0500000000000003');
  expect(await page.getByTestId('capstone-measurement').inputValue()).toBe('0.7');

  await cause.fill('   ');
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-error-cause')).toBeVisible();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'none');
  expect(await submissions(page)).toHaveLength(0);

  await cause.fill('計測側にデータ読み込みの待ち時間が含まれていたため。');
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect.poll(async () => (await submissions(page)).length).toBe(1);
});

test('CAP-02a: the required state and the shown ratio follow the exact decimals on both sides of 1.5', async ({ page }) => {
  test.setTimeout(120_000);
  await openFilled(page, '1.05', '0.7');
  await expectExactlyOneAndHalf(page);

  const ratio = page.getByTestId('capstone-ratio');
  const cause = page.getByTestId('capstone-cause');

  // just above, both written with eight decimals of difference
  await setPair(page, '1.05000001', '0.7');
  await expect(cause).toHaveAttribute('data-required', 'true');
  await expect.poll(async () => numAttr(ratio, 'data-value')).toBeGreaterThan(1.5);
  expect(await ratio.getAttribute('data-value')).not.toBe('1.5');

  // just below
  await setPair(page, '1.04999999', '0.7');
  await expect(cause).toHaveAttribute('data-required', 'false');
  await expect.poll(async () => numAttr(ratio, 'data-value')).toBeLessThan(1.5);
  expect(await ratio.getAttribute('data-value')).not.toBe('1.5');

  // just below by one unit in the last place of the typed estimate
  await setPair(page, '1.0499999999999998', '0.7');
  await expect(cause).toHaveAttribute('data-required', 'false');
  await expect.poll(async () => numAttr(ratio, 'data-value')).toBeLessThanOrEqual(1.5);

  // swapped direction, just above
  await setPair(page, '0.7', '1.0500000000000003');
  await expect(cause).toHaveAttribute('data-required', 'true');
  await expect.poll(async () => numAttr(ratio, 'data-value')).toBeGreaterThan(1.5);

  // back to exactly 1.5 by a different pair of decimals
  await setPair(page, '0.3', '0.2');
  await expectExactlyOneAndHalf(page);
  await setPair(page, '4.5', '3');
  await expectExactlyOneAndHalf(page);
  await setPair(page, '1.05', '0.7');
  await expectExactlyOneAndHalf(page);

  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect.poll(async () => (await submissions(page)).length).toBe(1);
});
