import { expect, test, type Page } from '@playwright/test';
import { DESKTOP, hydrated, jsonContainsNumber, numAttr, readTable } from '../helpers/b-flow';
import { fillCapstone, validCapstone, type CapstoneInputs } from '../helpers/b-flow-ladder';

// CAP-02b: a pair whose IEEE-754 values are exactly in ratio 3 to 2 is exactly 1.5, even when the shortest
// decimals of the two values are not. The required state, the schema and the shown ratio derive from one predicate.
// Contract: .omc/r3-1b/cap-binary.md and .omc/r3-1b/cap-clarification.md.
// The pair below is the first eligible one of the sweep: lo = 3 * 2^-44 and hi = lo * 1.5, verified independently.

test.use({ viewport: DESKTOP });

const LO = 1.7053025658242404e-13;
const HI = 2.5579538487363607e-13;

/** The next double above a positive finite x. */
function nextUp(x: number): number {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  view.setBigUint64(0, view.getBigUint64(0) + 1n);
  return view.getFloat64(0);
}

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

async function expectExactlyOneAndHalf(page: Page): Promise<void> {
  const ratio = page.getByTestId('capstone-ratio');
  await expect(ratio).toHaveAttribute('data-value', '1.5');
  await expect(ratio).toHaveText(/^\s*1\.5 倍\s*$/);
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'false');
}

test('CAP-02b: the literals are the verified pair, exactly 1.5 in binary', async () => {
  expect(LO).toBe(3 * 2 ** -44);
  expect(HI).toBe(LO * 1.5);
  expect(String(LO)).toBe('1.7053025658242404e-13');
  expect(String(HI)).toBe('2.5579538487363607e-13');
  expect(nextUp(HI)).toBeGreaterThan(HI);
});

test('CAP-02b: the larger value as estimate is exactly 1.5, needs no cause, and is stored', async ({ page }) => {
  test.setTimeout(120_000);
  const inputs = await openFilled(page, String(HI), String(LO));
  await expectExactlyOneAndHalf(page);

  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect(page.getByTestId('capstone-error-cause')).toHaveCount(0);
  await expect.poll(async () => (await submissions(page)).length).toBe(1);

  const report = (await submissions(page))[0]?.['report'];
  expect(report !== null && typeof report === 'object').toBe(true);
  expect(jsonContainsNumber(report, HI, 0), 'estimate is stored as typed').toBe(true);
  expect(jsonContainsNumber(report, LO, 0), 'measurement is stored as typed').toBe(true);
  expect(JSON.stringify(report).includes(inputs.assumption)).toBe(true);

  await page.reload();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  expect(await submissions(page), 'the stored row survives the reload').toHaveLength(1);
});

test('CAP-02b: the smaller value as estimate is exactly 1.5 in the other direction and is stored', async ({ page }) => {
  test.setTimeout(120_000);
  await openFilled(page, String(LO), String(HI));
  await expectExactlyOneAndHalf(page);

  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect(page.getByTestId('capstone-error-cause')).toHaveCount(0);
  await expect.poll(async () => (await submissions(page)).length).toBe(1);

  const report = (await submissions(page))[0]?.['report'];
  expect(jsonContainsNumber(report, HI, 0)).toBe(true);
  expect(jsonContainsNumber(report, LO, 0)).toBe(true);

  await page.reload();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  expect(await submissions(page)).toHaveLength(1);
});

test('CAP-02b: the next double above hi requires a cause, shows a ratio above 1.5, and refuses a blank submit', async ({ page }) => {
  test.setTimeout(120_000);
  const above = String(nextUp(HI));
  await openFilled(page, above, String(LO));

  const ratio = page.getByTestId('capstone-ratio');
  const cause = page.getByTestId('capstone-cause');
  await expect(cause).toHaveAttribute('data-required', 'true');
  await expect.poll(async () => numAttr(ratio, 'data-value')).toBeGreaterThan(1.5);
  expect(await ratio.getAttribute('data-value')).not.toBe('1.5');

  await page.getByTestId('capstone-submit').click();
  const error = page.getByTestId('capstone-error-cause');
  await expect(error).toBeVisible();
  expect((await error.innerText()).trim().length).toBeGreaterThan(0);
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'none');
  expect(await submissions(page), 'nothing is stored').toHaveLength(0);
  expect(await page.getByTestId('capstone-estimate').inputValue(), 'the draft is kept').toBe(above);
  expect(await page.getByTestId('capstone-measurement').inputValue()).toBe(String(LO));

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

test('CAP-02b: the swapped next double above hi also requires a cause', async ({ page }) => {
  test.setTimeout(120_000);
  await openFilled(page, String(LO), String(nextUp(HI)));

  const ratio = page.getByTestId('capstone-ratio');
  await expect(page.getByTestId('capstone-cause')).toHaveAttribute('data-required', 'true');
  await expect.poll(async () => numAttr(ratio, 'data-value')).toBeGreaterThan(1.5);

  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-error-cause')).toBeVisible();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'none');
  expect(await submissions(page)).toHaveLength(0);
});
