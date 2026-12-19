import { expect, test, type Page } from '@playwright/test';
import {
  DESKTOP,
  MODULES,
  at,
  debugRequirement,
  getProgress,
  hydrated,
  loadKey,
  loadManifest,
  loadQuiz,
  moduleBySlug,
  readTable,
} from '../helpers/b-flow';
import {
  ASSUMPTION_TEXT,
  answerQuiz,
  doDerive,
  estimateScopes,
  fillDerive,
  fillEstimate,
  passingCount,
  readDebugSummary,
  runDebugAttempt,
  submitAllFollowUps,
} from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

// ---------- derive ----------

for (const mod of MODULES) {
  test(`AC-G-13 ${mod.slug}: a wrong derive blank writes no progress, the right ones start the module`, async ({ page }) => {
    const key = loadKey(mod.slug);
    await page.goto(`learn/${mod.slug}`);
    await fillDerive(page, key, true);
    await expect(page.getByTestId('derive-result')).toHaveAttribute('data-correct', 'false');
    const row = await getProgress(page, mod.id);
    expect(row === null || ['locked', 'available'].includes(row.state)).toBe(true);
    await doDerive(page, mod.slug);
  });
}

// ---------- debug rung (D7) ----------

for (const mod of MODULES) {
  test(`D7 ${mod.slug}: a failing attempt stays in progress, a fresh attempt at the boundary passes`, async ({ page }) => {
    test.setTimeout(240_000);
    const ids = loadManifest(mod.slug).ladder.debug.caseIds;
    const req = debugRequirement(mod.slug, ids.length);
    expect(ids.length, 'case count follows decision D7').toBe(req.total);
    const failWrong = req.total - req.required + 1;
    const passWrong = req.total - req.required;
    await page.goto(`learn/${mod.slug}`);
    await doDerive(page, mod.slug);

    const first = await runDebugAttempt(page, mod.slug, new Set(ids.slice(0, failWrong)));
    expect(first).toMatchObject({ total: req.total, required: req.required, correct: req.total - failWrong, passed: false, complete: false });
    if (mod.slug === 'm8-eval-statistics') {
      const cal = page.getByTestId('debug-calibration');
      // cases 0..5 sure, 6..11 unsure; the first `failWrong` cases are wrong
      const sureWrong = Math.min(failWrong, 6);
      const unsureWrong = failWrong - sureWrong;
      await expect(cal).toHaveAttribute('data-sure-wrong', String(sureWrong));
      await expect(cal).toHaveAttribute('data-sure-correct', String(6 - sureWrong));
      await expect(cal).toHaveAttribute('data-unsure-wrong', String(unsureWrong));
      await expect(cal).toHaveAttribute('data-unsure-correct', String(6 - unsureWrong));
    }
    const mid = await getProgress(page, mod.id);
    expect(mid?.state).toBe('in_progress');
    expect(mid !== null && mid.ladder.debugTotalCount > 0 && mid.ladder.debugCorrectCount === mid.ladder.debugTotalCount).toBe(false);

    await page.getByTestId('debug-retry').click();
    await expect(page.getByTestId('debug-summary')).toHaveCount(0);
    await expect(page.getByTestId('debug-feedback')).toHaveCount(0);

    const second = await runDebugAttempt(page, mod.slug, new Set(ids.slice(0, passWrong)));
    expect(second).toMatchObject({ total: req.total, required: req.required, correct: req.total - passWrong, passed: true });
    if (mod.slug === 'm5-training-bugzoo') {
      await expect(page.getByTestId('debug-summary')).toHaveAttribute('data-followups-pending', '8');
      expect(second.complete).toBe(false);
      await submitAllFollowUps(page, ids, 'equal');
      await expect(page.getByTestId('debug-summary')).toHaveAttribute('data-complete', 'true');
      const fb = page.getByTestId('followup-feedback');
      await expect(fb).toHaveCount(8);
      const flags = await fb.evaluateAll((els) => els.map((e) => e.getAttribute('data-correct')));
      expect(flags.every((f) => f === 'true' || f === 'false'), 'follow-up correctness is recorded').toBe(true);
    } else {
      expect(second.complete).toBe(true);
    }
    const done = await getProgress(page, mod.id);
    expect(done?.ladder.debugTotalCount).toBe(req.required);
    expect(done?.ladder.debugCorrectCount).toBe(req.required);
  });
}

test('D7 M5: all eight causes right still records min(correct, required) = 6', async ({ page }) => {
  test.setTimeout(240_000);
  const slug = 'm5-training-bugzoo';
  const ids = loadManifest(slug).ladder.debug.caseIds;
  await page.goto(`learn/${slug}`);
  await doDerive(page, slug);
  const s = await runDebugAttempt(page, slug, new Set());
  expect(s).toMatchObject({ correct: 8, total: 8, required: 6, passed: true });
  await submitAllFollowUps(page, ids, 'a-greater');
  await expect
    .poll(async () => (await getProgress(page, moduleBySlug(slug).id))?.ladder.debugCorrectCount)
    .toBe(6);
  expect((await getProgress(page, moduleBySlug(slug).id))?.ladder.debugTotalCount).toBe(6);
});

test('AC-M1-05: three broken implementations, exactly 3 of 3 are required', async ({ page }) => {
  const slug = 'm1-autograd';
  const cases = page.getByTestId('debug-case');
  await page.goto(`learn/${slug}`);
  await hydrated(cases.first());
  await expect(cases).toHaveCount(3);
  const s = await runDebugAttempt(page, slug, new Set([at(loadManifest(slug).ladder.debug.caseIds, 2)]));
  expect(s).toMatchObject({ correct: 2, total: 3, required: 3, passed: false });
  expect((await readDebugSummary(page)).complete).toBe(false);
});

// ---------- estimate ----------

async function fermiBaseline(page: Page): Promise<{ expected: number; unit: string; scope: ReturnType<Page['locator']> }> {
  await page.goto('learn/m7-scaling-estimation');
  const drill = at(loadKey('m7-scaling-estimation').estimate.drills, 0, 'baseline drill');
  expect(Math.abs(drill.expected - 13088), 'M7 drill 0 is the 13,088 GPU hour baseline').toBeLessThanOrEqual(1);
  const scopes = await estimateScopes(page);
  const scope = at(scopes, 0, 'scope');
  await hydrated(scope.getByTestId('estimate-answer').first());
  return { expected: drill.expected, unit: drill.unit, scope };
}

test('AC-G-10 UI: no assumption is rejected, then 13,000 against 13,088 grades correct', async ({ page }) => {
  const b = await fermiBaseline(page);
  for (const blank of ['', '   ']) {
    await fillEstimate(b.scope, { answer: '13000', unit: b.unit, assumption: blank });
    await expect(b.scope.getByTestId('estimate-result').first()).toHaveAttribute('data-verdict', 'rejected');
  }
  expect((await getProgress(page, 'M7-SCALE'))?.ladder.estimatePassed ?? false).toBe(false);
  await fillEstimate(b.scope, { answer: '13000', unit: b.unit, assumption: ASSUMPTION_TEXT });
  await expect(b.scope.getByTestId('estimate-result').first()).toHaveAttribute('data-verdict', 'correct');
});

const VERDICT_CASES: { name: string; answer: (e: number) => string; unit?: string; verdict: string }[] = [
  { name: 'a wrong unit is incorrect', answer: (e) => String(e), unit: 'not-the-unit', verdict: 'incorrect' },
  { name: 'a factor 10^0.3 is partial', answer: (e) => String(e * 10 ** 0.3), verdict: 'partial' },
  { name: 'a factor 10^0.7 is incorrect', answer: (e) => String(e * 10 ** 0.7), verdict: 'incorrect' },
  { name: 'zero is incorrect', answer: () => '0', verdict: 'incorrect' },
  { name: 'a negative answer is incorrect', answer: (e) => String(-e), verdict: 'incorrect' },
];
for (const c of VERDICT_CASES) {
  test(`AC-G-10 UI: ${c.name} and never completes the rung`, async ({ page }) => {
    const b = await fermiBaseline(page);
    await fillEstimate(b.scope, { answer: c.answer(b.expected), unit: c.unit ?? b.unit, assumption: ASSUMPTION_TEXT });
    await expect(b.scope.getByTestId('estimate-result').first()).toHaveAttribute('data-verdict', c.verdict);
    expect((await getProgress(page, 'M7-SCALE'))?.ladder.estimatePassed ?? false).toBe(false);
  });
}

// ---------- quiz thresholds ----------

test('AC-G-11/quiz: 80 percent passes at the boundary and creates review cards for doubt and errors', async ({ page }) => {
  const slug = 'm1-autograd';
  const total = loadQuiz(slug).items.length;
  const need = passingCount(total);
  await page.goto(`learn/${slug}`);
  const out = await answerQuiz(page, slug, (i) => i >= total - need, (i) => (i === total - 1 ? 'unsure' : 'sure'));
  expect(out.wrongIds).toHaveLength(total - need);
  expect(out.score).toBeCloseTo(need / total, 12);
  expect(out.passed).toBe(need / total >= 0.8);
  expect(out.passed).toBe(true);
  await expect.poll(async () => (await readTable(page, 'quizAttempts')).filter((r) => r['quizId'] === slug).length).toBe(1);
  const cards = (await readTable(page, 'reviewCards')).filter((r) => r['source'] === 'quiz' && r['moduleId'] === 'M1-AUTOGRAD');
  expect(cards).toHaveLength(total - need + 1);
});

test('AC-G-11/quiz: one answer below 80 percent fails and the module does not pass', async ({ page }) => {
  const slug = 'm1-autograd';
  const total = loadQuiz(slug).items.length;
  const need = passingCount(total);
  await page.goto(`learn/${slug}`);
  const out = await answerQuiz(page, slug, (i) => i < need - 1);
  expect(out.passed).toBe(false);
  expect(out.score).toBeLessThan(0.8);
  expect((await getProgress(page, 'M1-AUTOGRAD'))?.state ?? 'none').not.toBe('passed');
  const cards = (await readTable(page, 'reviewCards')).filter((r) => r['source'] === 'quiz' && r['moduleId'] === 'M1-AUTOGRAD');
  expect(cards).toHaveLength(total - (need - 1));
});
