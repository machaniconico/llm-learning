import { expect, test, type Page } from '@playwright/test';
import { DESKTOP, hydrated, numAttr, readTable, typeInto } from '../helpers/b-flow';
import { ASSUMPTION_TEXT } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

const START = new Date('2026-12-20T10:00:00Z');

async function open(page: Page): Promise<void> {
  await page.clock.install({ time: START });
  await page.goto('learn/m7-scaling-estimation');
  const start = page.getByTestId('fermi-start');
  await hydrated(start);
  await expect(page.getByTestId('fermi-session')).toHaveAttribute('data-state', 'idle');
  await expect(page.getByTestId('fermi-session')).toHaveAttribute('data-total', '10');
  await start.click();
  await expect(page.getByTestId('fermi-session')).toHaveAttribute('data-state', 'running');
}

async function answerOne(page: Page, i: number, assumption = ASSUMPTION_TEXT): Promise<string> {
  const q = page.getByTestId('fermi-question');
  await expect(q).toBeVisible();
  const template = (await q.getAttribute('data-template-id')) ?? '';
  await typeInto(page.getByTestId('fermi-answer'), String(1000 * (i + 1)));
  await page.getByTestId('fermi-unit').fill('GPU hours');
  await page.getByTestId('fermi-assumption').fill(assumption);
  await page.locator(`input[name="fermi-confidence"][value="${i % 2 === 0 ? 'sure' : 'unsure'}"]`).check();
  await page.getByTestId('fermi-submit').click();
  return template;
}

async function storedAnswers(page: Page): Promise<Record<string, unknown>[]> {
  const rows = (await readTable(page, 'quizAttempts')).filter((r) => r['moduleId'] === 'M7-SCALE' && r['quizId'] === 'fermi-timed');
  expect(rows).toHaveLength(1);
  const answers = rows[0]?.['answers'];
  expect(Array.isArray(answers)).toBe(true);
  return answers as Record<string, unknown>[];
}

test('AC-M7-05: the timed mode holds 10 distinct questions and renders a calibration curve from stored answers', async ({ page }) => {
  test.setTimeout(120_000);
  await open(page);
  const seen: string[] = [];
  for (let i = 0; i < 10; i += 1) {
    await expect(page.getByTestId('fermi-question')).toHaveAttribute('data-index', String(i + 1));
    seen.push(await answerOne(page, i));
    if (i < 9) await expect(page.getByTestId('fermi-question')).toHaveAttribute('data-index', String(i + 2));
  }
  expect(new Set(seen).size, '10 distinct templates').toBe(10);
  const session = page.getByTestId('fermi-session');
  await expect(session).toHaveAttribute('data-state', 'finished');
  await expect(session).toHaveAttribute('data-answered', '10');
  await expect.poll(async () => (await storedAnswers(page)).length).toBe(10);
  const stored = await storedAnswers(page);
  expect(stored.map((a) => a['itemId'])).toEqual(seen);
  expect(stored.every((a) => typeof a['correct'] === 'boolean' && (a['confidence'] === 'sure' || a['confidence'] === 'unsure'))).toBe(true);

  const curve = page.getByTestId('calibration-curve');
  await expect(curve).toHaveAttribute('data-answered', '10');
  expect(await numAttr(curve, 'data-points')).toBeGreaterThanOrEqual(1);
  await page.reload();
  const again = page.getByTestId('calibration-curve');
  await expect(again).toHaveAttribute('data-answered', '10');
  expect(await numAttr(again, 'data-points')).toBeGreaterThanOrEqual(1);
});

test('AC-M7-05: an empty assumption is rejected without advancing; the session locks at 15 minutes', async ({ page }) => {
  test.setTimeout(120_000);
  await open(page);
  const first = await answerOne(page, 0, '   ');
  await expect(page.getByTestId('fermi-feedback')).toHaveAttribute('data-verdict', 'rejected');
  await expect(page.getByTestId('fermi-question')).toHaveAttribute('data-index', '1');
  await expect(page.getByTestId('fermi-question')).toHaveAttribute('data-template-id', first);
  await expect(page.getByTestId('fermi-session')).toHaveAttribute('data-answered', '0');

  await page.getByTestId('fermi-assumption').fill(ASSUMPTION_TEXT);
  await page.getByTestId('fermi-submit').click();
  await expect(page.getByTestId('fermi-question')).toHaveAttribute('data-index', '2');
  await answerOne(page, 1);
  await answerOne(page, 2);
  await expect(page.getByTestId('fermi-session')).toHaveAttribute('data-answered', '3');

  await page.clock.fastForward(890_000);
  const session = page.getByTestId('fermi-session');
  await expect(session).toHaveAttribute('data-state', 'running');
  const remaining = await numAttr(page.getByTestId('fermi-timer'), 'data-remaining-ms');
  expect(remaining).toBeGreaterThan(0);
  expect(remaining).toBeLessThanOrEqual(20_000);
  await expect(page.getByTestId('fermi-submit')).toBeEnabled();

  await page.clock.fastForward(30_000);
  await expect(session).toHaveAttribute('data-state', 'locked');
  await expect(session).toHaveAttribute('data-answered', '3');
  await expect(page.getByTestId('fermi-submit')).toBeDisabled();
  await expect.poll(async () => (await storedAnswers(page)).length).toBe(3);
  await expect(page.getByTestId('calibration-curve')).toHaveAttribute('data-answered', '3');
});
