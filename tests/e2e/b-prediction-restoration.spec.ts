import { expect, test, type BrowserContext, type Locator, type Page } from '@playwright/test';
import { z } from 'zod';
import {
  at,
  expectGateClosed,
  expectGateLocked,
  expectProgress,
  getProgress,
  hydrated,
  jsonContainsNumber,
  loadKey,
  loadManifest,
  newProfile,
  numAttr,
  readTable,
  submitPrediction,
  type Direction,
  type GateResult,
} from '../helpers/b-flow';
import { fillCapstone, readDebugSummary, runDebugAttempt, submitAllFollowUps, validCapstone } from '../helpers/b-flow-ladder';

// AC-G-09, AC-CAP-01, AC-M5: a revealed prediction gate is final. It survives reloads and other tabs,
// keeps its single original log row, and cannot be rewritten with hindsight.

const DIRECTIONS: readonly Direction[] = ['a-greater', 'b-greater', 'equal'];
const M4_SLUG = 'm4-transformer-gpt';
const M5_SLUG = 'm5-training-bugzoo';
const M5_ID = 'M5-TRAIN';
const HINDSIGHT_TEXT = '結果を見てから書き直した後づけの予測です。';

const M4_PLAN: readonly { id: string; text: string; choice: Direction }[] = [
  { id: 'm4-no-residual', text: '残差接続を外すと深い層で勾配が届かず、損失が悪化すると予想します。', choice: 'a-greater' },
  { id: 'm4-no-layernorm', text: '層正規化を外すと活性の尺度が崩れ、学習が不安定になると予想します。', choice: 'b-greater' },
  { id: 'm4-post-ln', text: '正規化の位置を変えても、差はほとんど出ないと予想します。', choice: 'equal' },
];

const logRowSchema = z
  .object({
    experimentId: z.string(),
    predictionText: z.string(),
    choice: z.string(),
    predictedAt: z.number(),
    revealedAt: z.number().nullable(),
  })
  .passthrough();
type LogRow = z.infer<typeof logRowSchema>;

interface Snapshot {
  result: GateResult;
  row: LogRow;
  choice: Direction;
}

// ---------- locators ----------

function m4Gate(page: Page, id: string): Locator {
  return page.locator('#stage-break').locator(`[data-testid="prediction-gate"][data-experiment-id="${id}"]`);
}
function m5Case(page: Page, caseId: string): Locator {
  return page.locator(`[data-testid="debug-case"][data-case-id="${caseId}"]`);
}
function m5Gate(page: Page, caseId: string): Locator {
  return m5Case(page, caseId).getByTestId('prediction-gate');
}
function capGate(page: Page): Locator {
  return page.getByTestId('prediction-gate');
}

// ---------- database and gate helpers ----------

async function logsFor(page: Page, experimentId: string): Promise<LogRow[]> {
  const rows = await readTable(page, 'predictionLogs');
  return rows.filter((r) => r['experimentId'] === experimentId).map((r) => logRowSchema.parse(r));
}

async function readRevealed(gate: Locator): Promise<GateResult> {
  const experimentId = (await gate.getAttribute('data-experiment-id')) ?? '';
  const res = gate.getByTestId('experiment-result');
  await expect(res).toBeVisible({ timeout: 30_000 });
  const aValue = (await res.getAttribute('data-setting-a-value')) ?? '';
  const bValue = (await res.getAttribute('data-setting-b-value')) ?? '';
  const direction = (await res.getAttribute('data-direction')) ?? '';
  const predictedAt = await numAttr(res, 'data-predicted-at');
  const revealedAt = await numAttr(res, 'data-revealed-at');
  expect(predictedAt).toBeLessThanOrEqual(revealedAt);
  return { experimentId, aValue, bValue, direction, predictedAt, revealedAt };
}

/** Submit the first prediction of a closed gate and capture what was stored. */
async function revealGate(page: Page, gate: Locator, text: string, choice: Direction): Promise<Snapshot> {
  await hydrated(gate);
  const id = await expectGateClosed(gate);
  const result = await submitPrediction(gate, text, choice);
  await expectGateLocked(page, gate, result);
  const rows = await logsFor(page, id);
  expect(rows, 'exactly one log row after the first prediction').toHaveLength(1);
  const row = at(rows, 0, 'log row');
  expect(row.predictionText).toBe(text);
  expect(row.choice.length).toBeGreaterThan(0);
  expect(row.predictedAt).toBe(result.predictedAt);
  expect(row.revealedAt).toBe(result.revealedAt);
  expect(row.predictedAt).toBeLessThanOrEqual(row.revealedAt ?? Number.NEGATIVE_INFINITY);
  return { result, row, choice };
}

async function expectDbKept(page: Page, snap: Snapshot): Promise<void> {
  const rows = await logsFor(page, snap.result.experimentId);
  expect(rows, 'one original log row, same id, text, choice and times').toEqual([snap.row]);
}

async function expectRestored(page: Page, gate: Locator, snap: Snapshot): Promise<void> {
  await hydrated(gate);
  expect(await readRevealed(gate), 'values, direction and times are the original ones').toEqual(snap.result);
  await expectGateLocked(page, gate, snap.result);
  await expectDbKept(page, snap);
}

function hindsightChoice(snap: Snapshot): Direction {
  const shown = DIRECTIONS.find((d) => d === snap.result.direction);
  if (shown !== undefined && shown !== snap.choice) return shown;
  return at(
    DIRECTIONS.filter((d) => d !== snap.choice),
    0,
    'other direction',
  );
}

async function tryAction(action: () => Promise<unknown>): Promise<void> {
  await action().catch(() => undefined);
}

/** Try every way the UI offers to rewrite a revealed (or stale) gate with knowledge of the result. */
async function attemptHindsight(page: Page, gate: Locator, snap: Snapshot): Promise<void> {
  const text = gate.getByTestId('prediction-text');
  if ((await text.count()) > 0 && (await text.isEditable())) {
    await tryAction(() => text.fill(HINDSIGHT_TEXT, { timeout: 3_000 }));
  }
  const radio = gate.getByTestId(`prediction-choice-${hindsightChoice(snap)}`);
  if ((await radio.count()) > 0 && (await radio.isEnabled())) {
    await tryAction(() => radio.click({ timeout: 3_000 }));
  }
  const submit = gate.getByTestId('prediction-submit');
  if ((await submit.count()) > 0 && (await submit.isEnabled())) {
    await tryAction(() => submit.click({ timeout: 3_000 }));
  }
  await page.waitForTimeout(600);
}

async function expectNothingRewritten(page: Page, gate: Locator, snap: Snapshot): Promise<void> {
  await attemptHindsight(page, gate, snap);
  await expectDbKept(page, snap);
  if ((await gate.getByTestId('experiment-result').count()) > 0) {
    expect(await readRevealed(gate), 'a visible result is still the original one').toEqual(snap.result);
  }
}

/** Two tabs load the closed gate. One reveals it. The stale tab then tries to rewrite it. */
async function staleTabCannotOverwrite(
  context: BrowserContext,
  url: string,
  find: (page: Page) => Locator,
  prepare: (page: Page) => Promise<void>,
  text: string,
  choice: Direction,
): Promise<void> {
  const tabA = await context.newPage();
  const tabB = await context.newPage();
  await tabA.goto(url);
  await tabB.goto(url);
  await prepare(tabA);
  await prepare(tabB);
  const staleGate = find(tabB);
  await hydrated(staleGate);
  await expectGateClosed(staleGate);
  const snap = await revealGate(tabA, find(tabA), text, choice);
  await expectNothingRewritten(tabB, staleGate, snap);
  await tabB.reload();
  await expectRestored(tabB, find(tabB), snap);
  await tabA.reload();
  await expectRestored(tabA, find(tabA), snap);
}

// ---------- M4 ----------

async function revealAllM4(page: Page): Promise<Snapshot[]> {
  const snaps: Snapshot[] = [];
  for (const step of M4_PLAN) {
    snaps.push(await revealGate(page, m4Gate(page, step.id), step.text, step.choice));
  }
  return snaps;
}

test.describe('M4 ablation gates are final once revealed', () => {
  test('survive reloads, stay independent and cannot be rewritten', async ({ browser }) => {
    test.setTimeout(240_000);
    const context = await newProfile(browser);
    try {
      const page = await context.newPage();
      await page.goto(`learn/${M4_SLUG}`);
      const [first, second, third] = [at(M4_PLAN, 0), at(M4_PLAN, 1), at(M4_PLAN, 2)];
      const s1 = await revealGate(page, m4Gate(page, first.id), first.text, first.choice);
      const s2 = await revealGate(page, m4Gate(page, second.id), second.text, second.choice);

      await page.reload();
      await expectRestored(page, m4Gate(page, first.id), s1);
      await expectRestored(page, m4Gate(page, second.id), s2);
      const untouched = m4Gate(page, third.id);
      await hydrated(untouched);
      await expectGateClosed(untouched);
      expect(await logsFor(page, third.id), 'a reload never reveals a gate nobody answered').toHaveLength(0);

      const s3 = await revealGate(page, untouched, third.text, third.choice);
      await page.reload();
      const all = [s1, s2, s3];
      for (const s of all) await expectRestored(page, m4Gate(page, s.result.experimentId), s);
      expect(new Set(all.map((s) => s.row.choice)).size, 'each gate keeps its own choice').toBe(3);

      for (const s of all) await expectNothingRewritten(page, m4Gate(page, s.result.experimentId), s);
      expect(await readTable(page, 'predictionLogs'), 'three gates, three rows').toHaveLength(3);
      for (const s of all) await expectRestored(page, m4Gate(page, s.result.experimentId), s);
    } finally {
      await context.close();
    }
  });

  test('a second tab shows the original results and cannot rewrite them', async ({ browser }) => {
    test.setTimeout(240_000);
    const context = await newProfile(browser);
    try {
      const tabA = await context.newPage();
      await tabA.goto(`learn/${M4_SLUG}`);
      const snaps = await revealAllM4(tabA);

      const tabB = await context.newPage();
      await tabB.goto(`learn/${M4_SLUG}`);
      for (const s of snaps) await expectRestored(tabB, m4Gate(tabB, s.result.experimentId), s);
      for (const s of snaps) await expectNothingRewritten(tabB, m4Gate(tabB, s.result.experimentId), s);

      await tabA.reload();
      for (const s of snaps) await expectRestored(tabA, m4Gate(tabA, s.result.experimentId), s);
      expect(await readTable(tabA, 'predictionLogs')).toHaveLength(3);
    } finally {
      await context.close();
    }
  });

  test('a stale tab opened before the reveal cannot overwrite the first prediction', async ({ browser }) => {
    test.setTimeout(240_000);
    const context = await newProfile(browser);
    try {
      const step = at(M4_PLAN, 1);
      await staleTabCannotOverwrite(
        context,
        `learn/${M4_SLUG}`,
        (p) => m4Gate(p, step.id),
        async () => undefined,
        step.text,
        step.choice,
      );
    } finally {
      await context.close();
    }
  });
});

// ---------- M5 ----------

function caseIds(): readonly string[] {
  return loadManifest(M5_SLUG).ladder.debug.caseIds;
}

async function optionCountsOf(page: Page, ids: readonly string[]): Promise<number[]> {
  const counts: number[] = [];
  for (const id of ids) {
    const c = m5Case(page, id);
    await hydrated(c);
    counts.push(await c.locator(`input[type="radio"][name="debug-${id}"]`).count());
  }
  return counts;
}

/** Choose the option at one DOM position in every case (the last option when a case is shorter). Returns the expected correct count from the answer key. */
async function answerCasesAtPosition(page: Page, ids: readonly string[], position: number): Promise<number> {
  const key = loadKey(M5_SLUG);
  let expected = 0;
  for (const id of ids) {
    const entry = key.debug.cases.find((c) => c.id === id);
    if (entry === undefined) throw new Error(`ladder key has no case ${id}`);
    const c = m5Case(page, id);
    await hydrated(c);
    const radios = c.locator(`input[type="radio"][name="debug-${id}"]`);
    const values = await radios.evaluateAll((els) => els.map((e) => (e as HTMLInputElement).value));
    expect(values.length, `case ${id} offers 2 or more options`).toBeGreaterThanOrEqual(2);
    expect(values, `case ${id} offers the keyed answer`).toContain(entry.correctOptionId);
    const index = Math.min(position, values.length - 1);
    const isCorrect = at(values, index, 'option') === entry.correctOptionId;
    if (isCorrect) expected += 1;
    await radios.nth(index).check();
    await c.getByTestId('debug-answer').click();
    await expect(c.getByTestId('debug-feedback')).toHaveAttribute('data-correct', isCorrect ? 'true' : 'false');
    await expect(radios.first(), 'only the first answer counts, so inputs lock').toBeDisabled();
  }
  return expected;
}

/** One full attempt at a constant position must fail the 6 of 8 requirement. */
async function attemptAt(page: Page, ids: readonly string[], position: number): Promise<void> {
  const expected = await answerCasesAtPosition(page, ids, position);
  const summary = await readDebugSummary(page);
  expect(summary.total).toBe(8);
  expect(summary.required).toBe(6);
  expect(summary.correct, `summary matches the key for constant position ${position}`).toBe(expected);
  expect(summary.correct, `constant position ${position} must not reach 6 of 8`).toBeLessThan(6);
  expect(summary.passed).toBe(false);
  expect(summary.complete).toBe(false);
}

async function expectDebugRungOpen(page: Page): Promise<void> {
  const row = await getProgress(page, M5_ID);
  expect(row === null || row.state === 'in_progress' || row.state === 'available' || row.state === 'locked', 'module is not passed').toBe(true);
  const full = row !== null && ladderFull(row.ladder.debugTotalCount, row.ladder.debugCorrectCount);
  expect(full, 'debug rung is not recorded as complete').toBe(false);
}

function ladderFull(total: number, correct: number): boolean {
  return total > 0 && correct === total;
}

async function expectFeedback(page: Page, caseId: string, snap: Snapshot): Promise<void> {
  await expect(m5Case(page, caseId).getByTestId('followup-feedback')).toHaveAttribute(
    'data-correct',
    snap.result.direction === snap.choice ? 'true' : 'false',
  );
}

/** The honest path: every case right, then one follow-up per case with rotating choices. */
async function honestM5(page: Page): Promise<Snapshot[]> {
  const ids = caseIds();
  const summary = await runDebugAttempt(page, M5_SLUG, new Set());
  expect(summary.total).toBe(8);
  expect(summary.required).toBe(6);
  expect(summary.passed).toBe(true);
  expect(summary.complete, 'the rung stays open until the follow-ups are done').toBe(false);
  const snaps: Snapshot[] = [];
  for (let i = 0; i < ids.length; i += 1) {
    const id = at(ids, i, 'case id');
    const choice = at(DIRECTIONS, i % DIRECTIONS.length, 'choice');
    const snap = await revealGate(page, m5Gate(page, id), `ケース${i + 1}の最小確認実験で原因を切り分けられると予想します。`, choice);
    await expectFeedback(page, id, snap);
    snaps.push(snap);
  }
  await expect(page.getByTestId('debug-summary')).toHaveAttribute('data-complete', 'true');
  return snaps;
}

test.describe('M5 follow-up gates are final once revealed', () => {
  test('the honest path still completes, then every follow-up survives reload and a second tab', async ({ browser }) => {
    test.setTimeout(420_000);
    const context = await newProfile(browser);
    try {
      const ids = caseIds();
      const page = await context.newPage();
      await page.goto(`learn/${M5_SLUG}`);
      const snaps = await honestM5(page);
      await expectProgress(
        page,
        M5_ID,
        (r) => r !== null && r.ladder.debugTotalCount === 6 && r.ladder.debugCorrectCount === 6,
        'debug evidence is stored as 6 of 6 required',
      );
      expect(await readTable(page, 'predictionLogs'), 'one log row per follow-up').toHaveLength(8);
      expect(new Set(snaps.map((s) => s.row.choice)).size, 'each follow-up keeps its own choice').toBe(3);

      await page.reload();
      for (let i = 0; i < ids.length; i += 1) {
        const id = at(ids, i, 'case id');
        const snap = at(snaps, i, 'snapshot');
        await expectRestored(page, m5Gate(page, id), snap);
        await expectFeedback(page, id, snap);
      }
      for (let i = 0; i < ids.length; i += 1) {
        await expectNothingRewritten(page, m5Gate(page, at(ids, i, 'case id')), at(snaps, i, 'snapshot'));
      }
      await expectProgress(
        page,
        M5_ID,
        (r) => r !== null && r.ladder.debugTotalCount === 6 && r.ladder.debugCorrectCount === 6,
        'hindsight attempts leave the stored debug evidence alone',
      );

      const tabB = await context.newPage();
      await tabB.goto(`learn/${M5_SLUG}`);
      for (let i = 0; i < ids.length; i += 1) {
        const id = at(ids, i, 'case id');
        const snap = at(snaps, i, 'snapshot');
        await expectRestored(tabB, m5Gate(tabB, id), snap);
        await expectFeedback(tabB, id, snap);
      }
      await expectNothingRewritten(tabB, m5Gate(tabB, at(ids, 0, 'case id')), at(snaps, 0, 'snapshot'));
      await expectNothingRewritten(tabB, m5Gate(tabB, at(ids, 7, 'case id')), at(snaps, 7, 'snapshot'));
      expect(await readTable(tabB, 'predictionLogs')).toHaveLength(8);
    } finally {
      await context.close();
    }
  });

  test('a stale tab opened before the reveal cannot overwrite a follow-up', async ({ browser }) => {
    test.setTimeout(300_000);
    const context = await newProfile(browser);
    try {
      const ids = caseIds();
      const target = at(ids, 0, 'case id');
      await staleTabCannotOverwrite(
        context,
        `learn/${M5_SLUG}`,
        (p) => m5Gate(p, target),
        async (p) => {
          await runDebugAttempt(p, M5_SLUG, new Set());
        },
        'この条件で最小の確認実験を行えば、原因を切り分けられると予想します。',
        'b-greater',
      );
    } finally {
      await context.close();
    }
  });

  for (const followUpChoice of DIRECTIONS) {
    test(`first option in every case and eight follow-ups all "${followUpChoice}" cannot pass 6 of 8`, async ({ browser }) => {
      test.setTimeout(300_000);
      const context = await newProfile(browser);
      try {
        const ids = caseIds();
        expect(ids).toHaveLength(8);
        const page = await context.newPage();
        await page.goto(`learn/${M5_SLUG}`);
        await attemptAt(page, ids, 0);
        const before = await readDebugSummary(page);
        await expect(page.getByTestId('debug-retry'), 'a failed attempt offers a fresh one').toBeVisible();

        await submitAllFollowUps(page, ids, followUpChoice);

        const after = await readDebugSummary(page);
        expect(after.correct, 'follow-ups never change the debug count').toBe(before.correct);
        expect(after.passed).toBe(false);
        expect(after.complete, 'follow-ups cannot complete a failed attempt').toBe(false);
        await expectDebugRungOpen(page);
        expect(await readTable(page, 'predictionLogs')).toHaveLength(8);
      } finally {
        await context.close();
      }
    });
  }

  test('no constant option position reaches 6 of 8, and a revealed follow-up survives retry', async ({ browser }) => {
    test.setTimeout(420_000);
    const context = await newProfile(browser);
    try {
      const ids = caseIds();
      const page = await context.newPage();
      await page.goto(`learn/${M5_SLUG}`);
      const longest = Math.max(...(await optionCountsOf(page, ids)));
      expect(longest).toBeGreaterThanOrEqual(2);

      await attemptAt(page, ids, 0);
      const firstId = at(ids, 0, 'case id');
      const kept = await revealGate(page, m5Gate(page, firstId), '再試行の前に記録した予測です。', 'equal');

      for (let position = 1; position < longest; position += 1) {
        await page.getByTestId('debug-retry').click();
        await expect(m5Case(page, firstId).locator(`input[type="radio"][name="debug-${firstId}"]`).first()).toBeEnabled();
        await expectRestored(page, m5Gate(page, firstId), kept);
        await expectNothingRewritten(page, m5Gate(page, firstId), kept);
        await attemptAt(page, ids, position);
      }
      await expectDebugRungOpen(page);
    } finally {
      await context.close();
    }
  });
});

// ---------- Capstone ----------

async function submissionRows(page: Page): Promise<Record<string, unknown>[]> {
  return readTable(page, 'capstoneSubmissions');
}

function expectReportHoldsTimes(report: unknown, snap: Snapshot): void {
  expect(jsonContainsNumber(report, snap.result.predictedAt, 0), 'report carries the original predictedAt').toBe(true);
  expect(jsonContainsNumber(report, snap.result.revealedAt, 0), 'report carries the original revealedAt').toBe(true);
}

async function expectSubmitted(page: Page): Promise<void> {
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted', { timeout: 30_000 });
}

test.describe('Capstone ablation gate is final once revealed', () => {
  test('a report cannot be stored before the prediction, then it carries the original times', async ({ browser }) => {
    test.setTimeout(300_000);
    const context = await newProfile(browser);
    try {
      const page = await context.newPage();
      await page.goto('capstone');
      const gate = capGate(page);
      await hydrated(gate);
      await fillCapstone(page, validCapstone(), false);
      await page.getByTestId('capstone-submit').click();
      await expect(page.getByTestId('capstone-error-ablation')).toBeVisible();
      await expect(page.getByTestId('capstone-error-ablation')).toHaveText(/\S/);
      expect(await submissionRows(page), 'an invalid submit stores nothing').toHaveLength(0);
      expect(await readTable(page, 'predictionLogs'), 'no prediction was recorded by the failed submit').toHaveLength(0);
      await expect(page.getByTestId('capstone-estimate'), 'typed values are kept').toHaveValue('12');

      const snap = await revealGate(page, gate, '除去した側の損失が大きくなると予想します。', 'a-greater');
      await page.getByTestId('capstone-submit').click();
      await expectSubmitted(page);
      await expect(page.getByTestId('capstone-error-ablation')).not.toBeVisible();
      const rows = await submissionRows(page);
      expect(rows).toHaveLength(1);
      const stored = at(rows, 0, 'submission');
      expectReportHoldsTimes(stored['report'], snap);

      await page.reload();
      await expectSubmitted(page);
      await expectRestored(page, capGate(page), snap);
      await expectNothingRewritten(page, capGate(page), snap);
      expect(await submissionRows(page), 'the stored report is untouched').toEqual(rows);
    } finally {
      await context.close();
    }
  });

  test('a prediction revealed before a reload is the one the report carries, also in a second tab', async ({ browser }) => {
    test.setTimeout(300_000);
    const context = await newProfile(browser);
    try {
      const page = await context.newPage();
      await page.goto('capstone');
      const snap = await revealGate(page, capGate(page), '除去した側の損失が大きくなると予想します。', 'b-greater');

      await page.reload();
      await expectRestored(page, capGate(page), snap);
      await expectNothingRewritten(page, capGate(page), snap);

      await fillCapstone(page, validCapstone(), false);
      await page.getByTestId('capstone-submit').click();
      await expectSubmitted(page);
      const rows = await submissionRows(page);
      expect(rows).toHaveLength(1);
      expectReportHoldsTimes(at(rows, 0, 'submission')['report'], snap);
      await expectDbKept(page, snap);

      const tabB = await context.newPage();
      await tabB.goto('capstone');
      await expectSubmitted(tabB);
      await expectRestored(tabB, capGate(tabB), snap);
      await expectNothingRewritten(tabB, capGate(tabB), snap);
      expect(await submissionRows(tabB), 'the second tab sees the same single submission').toEqual(rows);
    } finally {
      await context.close();
    }
  });

  test('a stale tab opened before the reveal cannot overwrite the first prediction', async ({ browser }) => {
    test.setTimeout(240_000);
    const context = await newProfile(browser);
    try {
      await staleTabCannotOverwrite(
        context,
        'capstone',
        capGate,
        async () => undefined,
        '除去した側の損失が大きくなると予想します。',
        'a-greater',
      );
    } finally {
      await context.close();
    }
  });
});
