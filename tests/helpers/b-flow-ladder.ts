import { expect, type Locator, type Page } from '@playwright/test';
import {
  at,
  debugRequirement,
  findNumberArray,
  hydrated,
  loadFixture,
  loadKey,
  loadManifest,
  loadQuiz,
  loadExercise,
  moduleBySlug,
  numAttr,
  expectProgress,
  expectGateClosed,
  submitPrediction,
  typeInto,
  press,
  readTable,
  type LadderKey,
} from './b-flow';

// ---------- Python runner ----------

export interface RunOutcome {
  status: string;
  errorCode: string | null;
  grade: { passed: number; total: number; allPassed: boolean } | null;
}

function squash(s: string): string {
  return s.replace(/\s+/g, '');
}

export async function setEditorCode(page: Page, code: string): Promise<void> {
  const exercise = page.getByTestId('python-exercise');
  await hydrated(exercise);
  const firstTab = exercise.getByRole('tab').first();
  if ((await firstTab.getAttribute('aria-selected')) !== 'true') await firstTab.click();
  const content = page.getByTestId('python-editor').locator('.cm-content');
  await expect(content).toBeVisible({ timeout: 60_000 });
  await content.click();
  await page.keyboard.press(process.platform === 'darwin' ? 'Meta+A' : 'Control+A');
  await page.keyboard.press('Backspace');
  await page.keyboard.insertText(code);
  const head = squash(code).slice(0, 80);
  await expect
    .poll(async () => squash(await content.innerText()).startsWith(head), { message: 'editor holds the inserted code' })
    .toBe(true);
}

async function armBusyObserver(page: Page): Promise<void> {
  await page.evaluate(() => {
    const w = window as unknown as { __bBusy?: boolean; __bObs?: MutationObserver };
    w.__bBusy = false;
    w.__bObs?.disconnect();
    const obs = new MutationObserver((records) => {
      for (const r of records) {
        const t = r.target as Element;
        if (t.getAttribute('data-testid') !== 'python-status') continue;
        const now = t.getAttribute('data-status');
        if (r.oldValue === 'loading' || r.oldValue === 'running' || now === 'loading' || now === 'running') {
          w.__bBusy = true;
        }
      }
    });
    obs.observe(document.body, { subtree: true, attributes: true, attributeFilter: ['data-status'], attributeOldValue: true });
    w.__bObs = obs;
  });
}

export async function readGrade(page: Page): Promise<RunOutcome['grade']> {
  const g = page.getByTestId('grade-result');
  if ((await g.count()) === 0) return null;
  return {
    passed: await numAttr(g, 'data-passed'),
    total: await numAttr(g, 'data-total'),
    allPassed: (await g.getAttribute('data-all-passed')) === 'true',
  };
}

export async function runPython(page: Page, button: 'python-run' | 'python-grade', timeoutMs = 150_000): Promise<RunOutcome> {
  await armBusyObserver(page);
  await page.getByTestId(button).click();
  await page.waitForFunction(
    () => {
      const w = window as unknown as { __bBusy?: boolean };
      const s = document.querySelector('[data-testid="python-status"]')?.getAttribute('data-status') ?? null;
      return w.__bBusy === true && s !== null && s !== 'idle' && s !== 'loading' && s !== 'running';
    },
    undefined,
    { timeout: timeoutMs },
  );
  const status = page.getByTestId('python-status');
  return {
    status: (await status.getAttribute('data-status')) ?? 'missing',
    errorCode: await status.getAttribute('data-error-code'),
    grade: button === 'python-grade' ? await readGrade(page) : null,
  };
}

export async function gradeCode(page: Page, code: string, timeoutMs?: number): Promise<RunOutcome> {
  await setEditorCode(page, code);
  return runPython(page, 'python-grade', timeoutMs);
}

// ---------- derive ----------

export async function fillDerive(page: Page, key: LadderKey, wrongFirst = false): Promise<void> {
  for (let i = 0; i < key.derive.blanks.length; i += 1) {
    const value = wrongFirst && i === 0 ? 'zzz' : at(key.derive.blanks, i, 'blank');
    await typeInto(page.getByTestId(`derive-blank-${i + 1}`), value);
  }
  await page.getByTestId('derive-check').click();
}

export async function doDerive(page: Page, slug: string): Promise<void> {
  const key = loadKey(slug);
  await fillDerive(page, key);
  await expect(page.getByTestId('derive-result')).toHaveAttribute('data-correct', 'true');
  await expectProgress(page, moduleBySlug(slug).id, (r) => r?.state === 'in_progress' && r.ladder.deriveCompleted, 'derive persisted');
}

// ---------- labs ----------

async function sliderKeys(locator: Locator, keys: readonly string[]): Promise<void> {
  await press(locator, keys);
}

export async function completeMission(page: Page, slug: string): Promise<void> {
  const lab = page.getByTestId(moduleBySlug(slug).labRoot);
  await hydrated(lab);
  switch (slug) {
    case 'm1-autograd':
      await page.getByTestId('autograd-forward').click();
      await page.getByTestId('autograd-backward').click();
      await typeInto(page.getByTestId('reuse-a'), '3');
      break;
    case 'm2-bpe':
      await typeInto(page.getByTestId('bpe-text'), '吾輩は猫である。吾輩は猫である。名前はまだ無い。名前はまだ無い。');
      await page.getByTestId('bpe-step').click();
      await typeInto(page.getByTestId('bpe-merge-count'), '10');
      await page.getByTestId('bpe-train').click();
      break;
    case 'm3-attention':
      await page.getByTestId('variant-gqa').click();
      await sliderKeys(page.getByTestId('rope-m-slider'), ['End']);
      await sliderKeys(page.getByTestId('rope-i-slider'), ['ArrowRight']);
      break;
    case 'm4-transformer-gpt':
      await typeInto(page.getByTestId('gpt-L'), '6');
      await page.getByTestId('gpt-tie-toggle').click();
      await typeInto(page.getByTestId('gpt-T'), '512');
      break;
    case 'm5-training-bugzoo': {
      const curves = page.locator('[data-testid="bugzoo-curve"]:not([data-case-id="baseline"])');
      await curves.nth(0).getByTestId('bugzoo-curve-focus').click();
      await page.getByTestId('bugzoo-overlay-baseline').click();
      await curves.nth(1).getByTestId('bugzoo-curve-focus').click();
      break;
    }
    case 'm6-sampling-kvcache':
      await typeInto(page.getByTestId('sampling-temperature'), '0.7');
      for (let i = 0; i < 3; i += 1) await page.getByTestId('kv-step').click();
      await typeInto(page.getByTestId('kv-tokens'), '12');
      break;
    case 'm7-scaling-estimation':
      await typeInto(page.getByTestId('scaling-params'), '13000000000');
      await typeInto(page.getByTestId('scaling-utilization'), '50');
      await page.getByTestId('scaling-fit-run').click();
      break;
    case 'm8-eval-statistics':
      await typeInto(page.getByTestId('stats-n'), '1000');
      await page.getByTestId('bootstrap-run').click();
      await expect(page.getByTestId('bootstrap-status')).toHaveAttribute('data-state', 'done', { timeout: 60_000 });
      await page.getByTestId('compare-run').click();
      break;
    default:
      throw new Error(`no mission driver for ${slug}`);
  }
  const mission = page.getByTestId('micro-mission');
  await expect(mission).toHaveAttribute('data-completed-steps', '3');
  await expect(mission).toHaveAttribute('data-complete', 'true');
  const manifest = loadManifest(slug);
  await expect
    .poll(
      async () => (await readTable(page, 'labProgress')).some((r) => r['completed'] === true && manifest.labIds.includes(String(r['labId']))),
      { message: 'labProgress completed row' },
    )
    .toBe(true);
}

// ---------- debug ----------

export interface DebugSummary {
  correct: number;
  total: number;
  required: number;
  passed: boolean;
  complete: boolean;
}

export async function answerDebugCase(
  page: Page,
  key: LadderKey,
  caseId: string,
  correct: boolean,
  confidence?: 'sure' | 'unsure',
): Promise<void> {
  const entry = key.debug.cases.find((c) => c.id === caseId);
  if (entry === undefined) throw new Error(`ladder key has no case ${caseId}`);
  const c = page.locator(`[data-testid="debug-case"][data-case-id="${caseId}"]`);
  await hydrated(c);
  const radios = c.locator(`input[type="radio"][name="debug-${caseId}"]`);
  const values = await radios.evaluateAll((els) => els.map((e) => (e as HTMLInputElement).value));
  expect(values.length, `case ${caseId} offers 2 or more options`).toBeGreaterThanOrEqual(2);
  expect(values, `case ${caseId} offers the keyed answer`).toContain(entry.correctOptionId);
  const chosen = correct ? entry.correctOptionId : at(values.filter((v) => v !== entry.correctOptionId), 0, 'wrong option');
  await c.locator(`input[type="radio"][name="debug-${caseId}"][value="${chosen}"]`).check();
  if (confidence !== undefined) {
    await c.locator(`input[type="radio"][name="debug-confidence-${caseId}"][value="${confidence}"]`).check();
  }
  await c.getByTestId('debug-answer').click();
  await expect(c.getByTestId('debug-feedback')).toHaveAttribute('data-correct', correct ? 'true' : 'false');
  await expect(radios.first(), 'only the first answer counts, so inputs lock').toBeDisabled();
}

export async function readDebugSummary(page: Page): Promise<DebugSummary> {
  const s = page.getByTestId('debug-summary');
  await expect(s).toBeVisible();
  return {
    correct: await numAttr(s, 'data-correct'),
    total: await numAttr(s, 'data-total'),
    required: await numAttr(s, 'data-required'),
    passed: (await s.getAttribute('data-passed')) === 'true',
    complete: (await s.getAttribute('data-complete')) === 'true',
  };
}

/** Answer every case. wrongIds are answered wrongly. M8 gets a confidence per case. */
export async function runDebugAttempt(page: Page, slug: string, wrongIds: ReadonlySet<string>): Promise<DebugSummary> {
  const key = loadKey(slug);
  const ids = loadManifest(slug).ladder.debug.caseIds;
  expect(key.debug.cases.map((c) => c.id), 'key case ids follow the manifest').toEqual(ids);
  for (let i = 0; i < ids.length; i += 1) {
    const id = at(ids, i, 'case id');
    const confidence = slug === 'm8-eval-statistics' ? (i < 6 ? 'sure' : 'unsure') : undefined;
    await answerDebugCase(page, key, id, !wrongIds.has(id), confidence);
  }
  return readDebugSummary(page);
}

export async function submitAllFollowUps(page: Page, caseIds: readonly string[], choice: 'a-greater' | 'b-greater' | 'equal' = 'equal'): Promise<void> {
  for (const id of caseIds) {
    const gate = page.locator(`[data-testid="debug-case"][data-case-id="${id}"]`).getByTestId('prediction-gate');
    await hydrated(gate);
    await expectGateClosed(gate);
    await submitPrediction(gate, 'この設定で最小の確認実験を行えば、原因を切り分けられると予想します。', choice);
  }
}

// ---------- estimate ----------

export interface EstimateInputs {
  answer: string;
  unit: string;
  assumption: string;
}

export async function fillEstimate(scope: Locator, inputs: EstimateInputs): Promise<void> {
  await typeInto(scope.getByTestId('estimate-answer').first(), inputs.answer);
  const unit = scope.getByTestId('estimate-unit').first();
  const tag = await unit.evaluate((el) => el.tagName);
  if (tag === 'SELECT') await unit.selectOption(inputs.unit);
  else await unit.fill(inputs.unit);
  await scope.getByTestId('estimate-assumption').first().fill(inputs.assumption);
  await scope.getByTestId('estimate-submit').first().click();
}

export async function estimateScopes(page: Page): Promise<Locator[]> {
  const wrappers = page.getByTestId('estimate-drill');
  const n = await wrappers.count();
  if (n === 0) return [page.locator('body')];
  return Array.from({ length: n }, (_, i) => wrappers.nth(i));
}

export const ASSUMPTION_TEXT = '代表的な設定を仮定し、公式どおりに桁を概算した。';

export async function doEstimates(page: Page, slug: string): Promise<void> {
  const key = loadKey(slug);
  const scopes = await estimateScopes(page);
  if (scopes.length > 1 || (await page.getByTestId('estimate-drill').count()) > 0) {
    expect(scopes.length, 'one estimate-drill per keyed drill').toBe(key.estimate.drills.length);
  }
  for (let i = 0; i < scopes.length; i += 1) {
    const drill = at(key.estimate.drills, i, 'drill');
    const scope = at(scopes, i, 'scope');
    await fillEstimate(scope, { answer: String(drill.expected), unit: drill.unit, assumption: ASSUMPTION_TEXT });
    await expect(scope.getByTestId('estimate-result').first()).toHaveAttribute('data-verdict', 'correct');
  }
  await expectProgress(page, moduleBySlug(slug).id, (r) => r?.ladder.estimatePassed === true, 'estimate persisted');
}

// ---------- defend ----------

export const DEFEND_TEXT =
  'この設計を選んだ理由は、数値で検証でき、代替案との差を実測で説明できるからです。前提と限界も合わせて述べます。';

export async function defendPrompt(prompt: Locator, text: string = DEFEND_TEXT): Promise<void> {
  await typeInto(prompt.getByTestId('defend-input').first(), text);
  const items = prompt.getByTestId('rubric-item');
  const n = await items.count();
  for (let i = 0; i < n; i += 1) {
    await items.nth(i).locator('input[type="radio"][value="1"]').check();
  }
  await prompt.getByTestId('defend-submit').first().click();
  await expect(prompt.getByTestId('defend-model-diff').first()).toBeVisible();
}

export async function doDefend(page: Page, slug: string): Promise<void> {
  const wrappers = page.getByTestId('defend-prompt');
  const n = await wrappers.count();
  if (n === 0) {
    await defendPrompt(page.locator('body'));
  } else {
    expect(n, 'one defend-prompt per manifest prompt').toBe(loadManifest(slug).ladder.defend.promptIds.length);
    for (let i = 0; i < n; i += 1) await defendPrompt(wrappers.nth(i));
  }
  await expectProgress(page, moduleBySlug(slug).id, (r) => r?.ladder.defendWritten === true, 'defend persisted');
}

// ---------- quiz ----------

export interface QuizOutcome {
  score: number;
  passed: boolean;
  wrongIds: string[];
}

/** correctIds decides which items are answered correctly. All answers carry the given confidence. */
export async function answerQuiz(
  page: Page,
  slug: string,
  isCorrect: (index: number) => boolean,
  confidenceFor: (index: number) => 'sure' | 'unsure' = () => 'sure',
): Promise<QuizOutcome> {
  const quiz = loadQuiz(slug);
  const wrongIds: string[] = [];
  const itemEls = page.getByTestId('quiz-item');
  await hydrated(itemEls.first());
  expect(await itemEls.count(), 'every quiz item is rendered').toBe(quiz.items.length);
  for (let i = 0; i < quiz.items.length; i += 1) {
    const item = at(quiz.items, i, 'quiz item');
    const el = page.locator(`[data-testid="quiz-item"][data-item-id="${item.id}"]`);
    const correct = isCorrect(i);
    const choice = correct ? item.correctChoiceId : at(item.choices.filter((c) => c.id !== item.correctChoiceId), 0, 'wrong choice').id;
    if (!correct) wrongIds.push(item.id);
    await el.locator(`input[type="radio"][value="${choice}"]`).first().check();
    await el.locator(`input[name="confidence-${item.id}"][value="${confidenceFor(i)}"]`).check();
  }
  await page.getByTestId('quiz-submit').click();
  const result = page.getByTestId('quiz-result');
  await expect(result).toBeVisible();
  return { score: await numAttr(result, 'data-score'), passed: (await result.getAttribute('data-passed')) === 'true', wrongIds };
}

export function passingCount(total: number): number {
  return Math.ceil(total * 0.8 - 1e-9);
}

// ---------- whole module ----------

export async function completeModule(page: Page, slug: string): Promise<void> {
  const mod = moduleBySlug(slug);
  await page.goto(`learn/${slug}`);
  await expect(page.locator('h1').first()).toBeVisible();
  await doDerive(page, slug);
  await completeMission(page, slug);

  const ex = loadExercise(slug);
  const grade = await gradeCode(page, ex.referenceSolution);
  expect(grade.grade?.allPassed, `${slug} reference passes every hidden test`).toBe(true);
  await expect(page.getByTestId('grade-result')).toHaveAttribute('data-all-passed', 'true');

  const ids = loadManifest(slug).ladder.debug.caseIds;
  const summary = await runDebugAttempt(page, slug, new Set());
  const req = debugRequirement(slug, ids.length);
  expect(summary.total).toBe(req.total);
  expect(summary.required).toBe(req.required);
  expect(summary.passed).toBe(true);
  if (slug === 'm5-training-bugzoo') {
    expect(summary.complete, 'follow-ups pending keeps the rung open').toBe(false);
    await submitAllFollowUps(page, ids);
    await expect(page.getByTestId('debug-summary')).toHaveAttribute('data-complete', 'true');
  } else {
    expect(summary.complete).toBe(true);
  }
  await expectProgress(
    page,
    mod.id,
    (r) => r !== null && r.ladder.debugTotalCount === req.required && r.ladder.debugCorrectCount === req.required,
    'debug evidence is min(correct, required)',
  );

  await doEstimates(page, slug);
  await doDefend(page, slug);
  const before = await expectState(page, mod.id);
  expect(before, 'module is not passed before the quiz').not.toBe('passed');
  const quiz = await answerQuiz(page, slug, () => true);
  expect(quiz.passed).toBe(true);
  expect(quiz.score).toBe(1);
  await expectProgress(
    page,
    mod.id,
    (r) =>
      r !== null &&
      r.state === 'passed' &&
      r.enteredAtMs !== null &&
      r.ladder.deriveCompleted &&
      r.ladder.implementPassRate === 1 &&
      r.ladder.debugCorrectCount === r.ladder.debugTotalCount &&
      r.ladder.debugTotalCount > 0 &&
      r.ladder.estimatePassed &&
      r.ladder.defendWritten &&
      r.ladder.quizScore >= 0.8,
    `${slug} reaches passed with full ladder evidence`,
  );
}

async function expectState(page: Page, moduleId: string): Promise<string> {
  const rows = await readTable(page, 'moduleProgress');
  const row = rows.find((r) => r['moduleId'] === moduleId);
  return String(row?.['state'] ?? 'none');
}

// ---------- capstone ----------

export interface CapstoneInputs {
  lossPoints: number[];
  estimate: string;
  measurement: string;
  estimateUnit: string;
  measurementUnit: string;
  assumption: string;
  cause: string;
}

export function realLossCurve(count: number): number[] {
  const arr = findNumberArray(loadFixture('m5-training-bugzoo'), 20);
  if (arr === null) throw new Error('tests/fixtures/m5-training-bugzoo.json has no array of 20 or more per-step losses');
  return arr.slice(0, count);
}

export const CAPSTONE_DEFENCE: readonly string[] = [
  '損失曲線は固定シードの実学習で得た値であり、再実行しても同じ曲線になるから信頼できます。',
  '予測を先に記録してから結果を見たので、後づけの説明ではないと示せます。',
  '見積りと実測の比は一倍半以内を目標とし、外れた場合は原因を仮説として書き残しました。',
  '最小の追加実験で原因を切り分ける方針を採り、変更点は一つに絞りました。',
  '残る限界は小さなモデルであることで、規模を上げたときの傾向は別に確かめる必要があります。',
];

/** skipRatingOfPrompt: zero-based prompt whose first rubric item is left unrated. */
export async function fillCapstone(
  page: Page,
  inputs: CapstoneInputs,
  revealGate: boolean,
  skipRatingOfPrompt?: number,
): Promise<void> {
  await typeInto(page.getByTestId('capstone-loss-curve'), inputs.lossPoints.map(String).join(', '));
  if (revealGate) {
    const gate = page.getByTestId('prediction-gate');
    await hydrated(gate);
    await expectGateClosed(gate);
    await submitPrediction(gate, '除去した側の損失が大きくなると予想します。', 'b-greater');
  }
  await typeInto(page.getByTestId('capstone-estimate'), inputs.estimate);
  await page.getByTestId('capstone-estimate-unit').fill(inputs.estimateUnit);
  await typeInto(page.getByTestId('capstone-measurement'), inputs.measurement);
  await page.getByTestId('capstone-measurement-unit').fill(inputs.measurementUnit);
  await page.getByTestId('capstone-assumption').fill(inputs.assumption);
  if (inputs.cause !== '') await page.getByTestId('capstone-cause').fill(inputs.cause);
  const prompts = page.getByTestId('defend-prompt');
  expect(await prompts.count(), 'five defence prompts').toBe(5);
  for (let i = 0; i < 5; i += 1) {
    const p = prompts.nth(i);
    await p.getByTestId('defend-input').fill(at(CAPSTONE_DEFENCE, i, 'defence'));
    const items = p.getByTestId('rubric-item');
    const n = await items.count();
    expect(n, 'each prompt has rubric items').toBeGreaterThanOrEqual(1);
    for (let j = 0; j < n; j += 1) {
      if (i === skipRatingOfPrompt && j === 0) continue;
      await items.nth(j).locator('input[type="radio"][value="2"]').check();
    }
  }
}

export function validCapstone(): CapstoneInputs {
  return {
    lossPoints: realLossCurve(10),
    estimate: '12',
    measurement: '8',
    estimateUnit: 'GPU hours',
    measurementUnit: 'GPU hours',
    assumption: '稼働率を四割と仮定し、六ND の式で見積もった。',
    cause: '',
  };
}
