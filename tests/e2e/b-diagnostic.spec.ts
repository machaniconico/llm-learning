import { expect, test, type Page } from '@playwright/test';
import { DESKTOP, MODULES, at, hydrated, loadDiagnostic, readTable, type DiagnosticQuestion } from '../helpers/b-flow';

test.use({ viewport: DESKTOP });

type Pick = 'correct' | 'wrong' | 'skip';

/** Routing table from decision section 5: [total items, needed]. Index = module number. */
const RULES: Record<number, { total: number; needed: number }> = {
  1: { total: 4, needed: 3 },
  2: { total: 3, needed: 2 },
  3: { total: 4, needed: 3 },
  4: { total: 4, needed: 3 },
  5: { total: 4, needed: 3 },
  6: { total: 4, needed: 3 },
  7: { total: 4, needed: 3 },
  8: { total: 3, needed: 2 },
};

function moduleNo(q: DiagnosticQuestion): number {
  const m = /^M(\d)/.exec(q.moduleId);
  if (m === null) throw new Error(`moduleId ${q.moduleId} does not start with M<digit>`);
  return Number(m[1]);
}

interface Plan {
  /** number of correct answers wanted per module; modules not listed use `rest` */
  correct: Record<number, number>;
  rest: 'all' | 'none' | 'skip';
  confidence: 'sure' | 'unsure';
}

function pickFor(q: DiagnosticQuestion, indexInModule: number, plan: Plan): Pick {
  const want = plan.correct[moduleNo(q)];
  if (want !== undefined) return indexInModule < want ? 'correct' : 'wrong';
  if (plan.rest === 'all') return 'correct';
  return plan.rest === 'none' ? 'wrong' : 'skip';
}

interface Answered {
  correctByModule: Record<number, number>;
  expected: Map<string, { correct: boolean; confidence: string }>;
}

async function answerAll(page: Page, plan: Plan): Promise<Answered> {
  const questions = loadDiagnostic();
  expect(questions.length, 'diagnostic has 30 items').toBe(30);
  await page.goto('diagnostic');
  const items = page.getByTestId('diagnostic-item');
  await hydrated(items.first());
  await expect(items).toHaveCount(30);
  const seen: Record<number, number> = {};
  const correctByModule: Record<number, number> = {};
  const expected = new Map<string, { correct: boolean; confidence: string }>();
  for (const q of questions) {
    const no = moduleNo(q);
    const idx = seen[no] ?? 0;
    seen[no] = idx + 1;
    const pick = pickFor(q, idx, plan);
    if (pick === 'skip') continue;
    const index = pick === 'correct' ? q.correctIndex : (q.correctIndex + 1) % q.choices.length;
    const item = page.locator(`[data-testid="diagnostic-item"][data-item-id="${q.id}"]`);
    await item.locator(`input[type="radio"][name="diag-${q.id}"][value="${index}"]`).check();
    await item.locator(`input[name="diag-confidence-${q.id}"][value="${plan.confidence}"]`).check();
    if (pick === 'correct') correctByModule[no] = (correctByModule[no] ?? 0) + 1;
    expected.set(q.id, { correct: pick === 'correct', confidence: plan.confidence });
  }
  await page.getByTestId('diagnostic-submit').click();
  return { correctByModule, expected };
}

function startFor(correctByModule: Record<number, number>): string {
  for (let n = 1; n <= 8; n += 1) {
    const rule = RULES[n];
    if (rule === undefined) throw new Error('rule table');
    if ((correctByModule[n] ?? 0) < rule.needed) return at(MODULES, n - 1, 'module').id;
  }
  return 'capstone';
}

async function verify(page: Page, answered: Answered): Promise<void> {
  const result = page.getByTestId('diagnostic-result');
  const start = startFor(answered.correctByModule);
  await expect(result).toHaveAttribute('data-start', start);
  const total = Object.values(answered.correctByModule).reduce((a, b) => a + b, 0);
  await expect(result).toHaveAttribute('data-correct-count', String(total));
  const scores = page.getByTestId('diagnostic-module-score');
  await expect(scores).toHaveCount(8);
  for (let n = 1; n <= 8; n += 1) {
    const rule = RULES[n];
    if (rule === undefined) throw new Error('rule table');
    const row = page.locator(`[data-testid="diagnostic-module-score"][data-module-id="${at(MODULES, n - 1).id}"]`);
    const c = answered.correctByModule[n] ?? 0;
    await expect(row).toHaveAttribute('data-total', String(rule.total));
    await expect(row).toHaveAttribute('data-correct', String(c));
    await expect(row).toHaveAttribute('data-cleared', c >= rule.needed ? 'true' : 'false');
  }
  const link = page.getByTestId('diagnostic-start-link');
  const slug = start === 'capstone' ? 'capstone' : `learn/${at(MODULES, MODULES.findIndex((m) => m.id === start)).slug}`;
  await expect(link).toHaveAttribute('href', `/llm-learning/${slug}`);

  await expect
    .poll(async () => (await readTable(page, 'meta')).find((r) => r['key'] === 'diagnostic.start')?.['value'], {
      message: 'meta diagnostic.start',
    })
    .toBe(start);
  const attempts = (await readTable(page, 'quizAttempts')).filter((r) => r['moduleId'] === 'DIAGNOSTIC');
  expect(attempts).toHaveLength(1);
  expect(attempts[0]?.['quizId']).toBe('diagnostic-30q');
  const rows = attempts[0]?.['answers'];
  expect(Array.isArray(rows)).toBe(true);
  for (const [id, exp] of answered.expected) {
    const found = (rows as Record<string, unknown>[]).find((r) => r['itemId'] === id);
    expect(found, `stored answer for ${id}`).toBeDefined();
    expect(found?.['correct']).toBe(exp.correct);
    expect(found?.['confidence']).toBe(exp.confidence);
  }
  const progress = await readTable(page, 'moduleProgress');
  expect(
    progress.filter((r) => ['in_progress', 'passed', 'retained', 'mastered'].includes(String(r['state']))),
    'routing never changes mastery (X2)',
  ).toEqual([]);
}

test('AC-G-11: the page holds 30 items spread 4,3,4,4,4,4,4,3', async () => {
  const counts = new Array<number>(8).fill(0);
  for (const q of loadDiagnostic()) {
    const i = moduleNo(q) - 1;
    counts[i] = (counts[i] ?? 0) + 1;
  }
  expect(counts).toEqual([4, 3, 4, 4, 4, 4, 4, 3]);
});

test('AC-G-11: all correct with doubtful confidence still routes to the capstone', async ({ page }) => {
  const a = await answerAll(page, { correct: {}, rest: 'all', confidence: 'unsure' });
  await verify(page, a);
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'capstone');
});

test('AC-G-11: thresholds sit on the boundary (M1 3/4, M2 2/3, M3 3/4 clear, M4 2/4 does not)', async ({ page }) => {
  const a = await answerAll(page, { correct: { 1: 3, 2: 2, 3: 3, 4: 2 }, rest: 'all', confidence: 'sure' });
  await verify(page, a);
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M4-GPT');
});

test('AC-G-11: one short of the threshold in M1 starts at M1 even if all later modules clear', async ({ page }) => {
  const a = await answerAll(page, { correct: { 1: 2 }, rest: 'all', confidence: 'sure' });
  await verify(page, a);
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M1-AUTOGRAD');
});

test('AC-G-11: M2 with 1/3 starts at M2 even when every other module clears', async ({ page }) => {
  const a = await answerAll(page, { correct: { 2: 1 }, rest: 'all', confidence: 'sure' });
  await verify(page, a);
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M2-BPE');
});

test('AC-G-11: M8 at exactly 2/3 clears and M8 at 1/3 does not', async ({ page, browser }) => {
  const a = await answerAll(page, { correct: { 8: 2 }, rest: 'all', confidence: 'sure' });
  await verify(page, a);
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'capstone');
  const ctx = await browser.newContext({ baseURL: test.info().project.use.baseURL, viewport: DESKTOP });
  try {
    const p2 = await ctx.newPage();
    const b = await answerAll(p2, { correct: { 8: 1 }, rest: 'all', confidence: 'sure' });
    await verify(p2, b);
    await expect(p2.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M8-EVAL');
  } finally {
    await ctx.close();
  }
});

test('AC-G-11: unanswered items count as wrong', async ({ page }) => {
  const a = await answerAll(page, { correct: { 1: 4, 2: 3, 3: 4 }, rest: 'skip', confidence: 'sure' });
  await verify(page, a);
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M4-GPT');
});

test('AC-G-11: an empty submission returns M1 without breaking the page', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const a = await answerAll(page, { correct: {}, rest: 'skip', confidence: 'sure' });
  await verify(page, a);
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M1-AUTOGRAD');
  expect(errors).toEqual([]);
});
