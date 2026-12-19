import fs from 'node:fs';
import path from 'node:path';
import matter from 'gray-matter';
import { expect, test, type Browser, type BrowserContext, type Locator, type Page } from '@playwright/test';
import { z } from 'zod';

export const DESKTOP = { width: 1440, height: 900 } as const;
export const MOBILE = { width: 390, height: 844 } as const;
export const THEME_KEY = 'llm-learning:theme';

export interface ModuleInfo {
  readonly id: string;
  readonly slug: string;
  readonly phase: number;
  readonly labRoot: string;
}

export const MODULES: readonly ModuleInfo[] = [
  { id: 'M1-AUTOGRAD', slug: 'm1-autograd', phase: 0, labRoot: 'autograd-lab' },
  { id: 'M2-BPE', slug: 'm2-bpe', phase: 0, labRoot: 'bpe-lab' },
  { id: 'M3-ATTN', slug: 'm3-attention', phase: 1, labRoot: 'attention-rope-lab' },
  { id: 'M4-GPT', slug: 'm4-transformer-gpt', phase: 2, labRoot: 'gpt-lab' },
  { id: 'M5-TRAIN', slug: 'm5-training-bugzoo', phase: 2, labRoot: 'bugzoo-lab' },
  { id: 'M6-SAMPLE', slug: 'm6-sampling-kvcache', phase: 3, labRoot: 'sampling-lab' },
  { id: 'M7-SCALE', slug: 'm7-scaling-estimation', phase: 4, labRoot: 'scaling-lab' },
  { id: 'M8-EVAL', slug: 'm8-eval-statistics', phase: 4, labRoot: 'evalstats-lab' },
];
export const NEW_MODULES: readonly ModuleInfo[] = MODULES.filter((m) => m.slug !== 'm3-attention');

/** prerequisite id to dependent id, from decision D1 */
export const DAG_EDGES: readonly (readonly [string, string])[] = [
  ['M3-ATTN', 'M1-AUTOGRAD'],
  ['M3-ATTN', 'M2-BPE'],
  ['M1-AUTOGRAD', 'M4-GPT'],
  ['M2-BPE', 'M4-GPT'],
  ['M4-GPT', 'M5-TRAIN'],
  ['M4-GPT', 'M6-SAMPLE'],
  ['M5-TRAIN', 'M7-SCALE'],
  ['M6-SAMPLE', 'M7-SCALE'],
  ['M5-TRAIN', 'M8-EVAL'],
];

export interface PageInfo {
  readonly key: string;
  readonly path: string;
}
export const ALL_PAGES: readonly PageInfo[] = [
  { key: 'home', path: './' },
  ...MODULES.map((m) => ({ key: m.slug, path: `learn/${m.slug}` })),
  { key: 'diagnostic', path: 'diagnostic' },
  { key: 'capstone', path: 'capstone' },
  { key: 'review', path: 'review' },
  { key: 'reference', path: 'reference' },
  { key: 'progress', path: 'progress' },
];
export const NINE_NEW_PAGES: readonly PageInfo[] = ALL_PAGES.filter(
  (p) => NEW_MODULES.some((m) => p.key === m.slug) || p.key === 'diagnostic' || p.key === 'capstone',
);

export function moduleBySlug(slug: string): ModuleInfo {
  const found = MODULES.find((m) => m.slug === slug);
  if (found === undefined) throw new Error(`unknown module slug ${slug}`);
  return found;
}
export function moduleById(id: string): ModuleInfo {
  const found = MODULES.find((m) => m.id === id);
  if (found === undefined) throw new Error(`unknown module id ${id}`);
  return found;
}

export function at<T>(arr: readonly T[], i: number, what = 'item'): T {
  const v = arr[i];
  if (v === undefined) throw new Error(`${what}[${i}] is missing (length ${arr.length})`);
  return v;
}

/** D7 required correct counts. Returns [total, required]. */
export function debugRequirement(slug: string, caseCount: number): { total: number; required: number } {
  if (slug === 'm1-autograd') return { total: 3, required: 3 };
  if (slug === 'm5-training-bugzoo') return { total: 8, required: 6 };
  if (slug === 'm8-eval-statistics') return { total: 12, required: 10 };
  return { total: caseCount, required: caseCount };
}

// ---------- file loaders ----------

function repoPath(...parts: string[]): string {
  return path.resolve(process.cwd(), ...parts);
}
export function readJson(rel: string): unknown {
  return JSON.parse(fs.readFileSync(repoPath(rel), 'utf8')) as unknown;
}

const manifestSchema = z
  .object({
    id: z.string(),
    slug: z.string(),
    title: z.string(),
    titleEn: z.string(),
    prerequisites: z.array(z.string()),
    labIds: z.array(z.string()).min(1),
    ladder: z
      .object({
        derive: z.object({ itemIds: z.array(z.string()).min(1) }).passthrough(),
        implement: z.object({ exerciseId: z.string() }).passthrough(),
        debug: z.object({ caseIds: z.array(z.string()).min(1) }).passthrough(),
        estimate: z.object({ drillIds: z.array(z.string()).min(1) }).passthrough(),
        defend: z.object({ promptIds: z.array(z.string()).min(1) }).passthrough(),
      })
      .passthrough(),
  })
  .passthrough();
export type ManifestLite = z.infer<typeof manifestSchema>;

export function loadManifest(slug: string): ManifestLite {
  const raw = fs.readFileSync(repoPath('src/content/modules', `${slug}.mdx`), 'utf8');
  return manifestSchema.parse(matter(raw).data as unknown);
}

const exerciseSchema = z
  .object({
    id: z.string(),
    tier: z.literal('A'),
    title: z.string(),
    entryPoints: z.array(z.string()),
    starterCode: z.string(),
    referenceSolution: z.string(),
    hiddenTests: z.string(),
    mutants: z.array(z.object({ id: z.string(), description: z.string(), code: z.string() })),
  })
  .passthrough();
export type ExerciseFile = z.infer<typeof exerciseSchema>;
export function loadExercise(slug: string): ExerciseFile {
  return exerciseSchema.parse(readJson(`src/content/exercises/${slug}.json`));
}

const quizSchema = z
  .object({
    id: z.string(),
    items: z
      .array(
        z
          .object({
            id: z.string(),
            prompt: z.string(),
            choices: z.array(z.object({ id: z.string(), text: z.string() })).min(2),
            correctChoiceId: z.string(),
            explanation: z.string(),
          })
          .passthrough(),
      )
      .min(1),
  })
  .passthrough();
export type QuizFile = z.infer<typeof quizSchema>;
export function loadQuiz(slug: string): QuizFile {
  return quizSchema.parse(readJson(`src/content/quizzes/${slug}.json`));
}

const diagnosticSchema = z
  .object({
    questions: z.array(
      z
        .object({
          id: z.string(),
          moduleId: z.string(),
          prompt: z.string(),
          choices: z.array(z.string()).min(2),
          correctIndex: z.number().int().min(0),
        })
        .passthrough(),
    ),
  })
  .passthrough();
export type DiagnosticQuestion = z.infer<typeof diagnosticSchema>['questions'][number];
export function loadDiagnostic(): DiagnosticQuestion[] {
  return diagnosticSchema.parse(readJson('src/content/quizzes/diagnostic-30q.json')).questions;
}

const ladderKeySchema = z
  .object({
    id: z.string(),
    derive: z.object({ blanks: z.array(z.string().min(1)).min(1) }).passthrough(),
    debug: z
      .object({
        cases: z.array(z.object({ id: z.string(), correctOptionId: z.string() }).passthrough()).min(1),
      })
      .passthrough(),
    estimate: z
      .object({
        drills: z
          .array(z.object({ id: z.string(), expected: z.number().positive(), unit: z.string().min(1) }).passthrough())
          .min(1),
      })
      .passthrough(),
  })
  .passthrough();
export type LadderKey = z.infer<typeof ladderKeySchema>;
export function loadKey(slug: string): LadderKey {
  return ladderKeySchema.parse(readJson(`src/content/ladder/${slug}.json`));
}

export function loadFixture(slug: string): unknown {
  return readJson(`tests/fixtures/${slug}.json`);
}

const notationSchema = z
  .object({
    symbols: z.array(z.object({ id: z.string(), name: z.string(), nameEn: z.string() }).passthrough()),
  })
  .passthrough();
export function loadNotation(file: 'notation' | 'notation-1b'): z.infer<typeof notationSchema>['symbols'] {
  return notationSchema.parse(readJson(`src/content/glossary/${file}.json`)).symbols;
}

// ---------- JSON search helpers ----------

export function jsonContainsNumber(value: unknown, target: number, relTol: number): boolean {
  const stack: unknown[] = [value];
  while (stack.length > 0) {
    const cur = stack.pop();
    if (typeof cur === 'number') {
      if (Math.abs(cur - target) <= relTol * Math.max(1, Math.abs(target))) return true;
    } else if (Array.isArray(cur)) {
      for (const v of cur as unknown[]) stack.push(v);
    } else if (cur !== null && typeof cur === 'object') {
      for (const v of Object.values(cur as Record<string, unknown>)) stack.push(v);
    }
  }
  return false;
}

export function findNumberArray(value: unknown, minLen: number): number[] | null {
  const stack: unknown[] = [value];
  while (stack.length > 0) {
    const cur = stack.pop();
    if (Array.isArray(cur)) {
      const arr = cur as unknown[];
      if (arr.length >= minLen && arr.every((v) => typeof v === 'number' && Number.isFinite(v))) {
        return arr as number[];
      }
      for (const v of arr) stack.push(v);
    } else if (cur !== null && typeof cur === 'object') {
      for (const v of Object.values(cur as Record<string, unknown>)) stack.push(v);
    }
  }
  return null;
}

export function closeTo(actual: number, expected: number, tol: number): boolean {
  return Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected));
}

// ---------- browser helpers ----------

export async function newProfile(browser: Browser, viewport: { width: number; height: number } = DESKTOP): Promise<BrowserContext> {
  const baseURL = test.info().project.use.baseURL;
  return browser.newContext({ baseURL, viewport });
}

/** Wait until the Astro island holding the element is hydrated (no `ssr` attribute). */
export async function hydrated(locator: Locator): Promise<void> {
  await locator.scrollIntoViewIfNeeded({ timeout: 5_000 }).catch(() => undefined);
  await expect
    .poll(
      async () =>
        locator.evaluate((el) => {
          const island = el.closest('astro-island');
          return island === null ? true : !island.hasAttribute('ssr');
        }),
      { timeout: 30_000, message: 'island hydration' },
    )
    .toBe(true);
}

export async function typeInto(locator: Locator, value: string): Promise<void> {
  await hydrated(locator);
  await locator.fill(value);
}

export async function press(locator: Locator, keys: readonly string[]): Promise<void> {
  await hydrated(locator);
  await locator.focus();
  for (const k of keys) await locator.press(k);
}

export async function numAttr(locator: Locator, name: string): Promise<number> {
  const raw = await locator.getAttribute(name);
  if (raw === null) throw new Error(`attribute ${name} is missing`);
  const n = Number(raw);
  if (!Number.isFinite(n)) throw new Error(`attribute ${name}=${raw} is not a finite number`);
  return n;
}

export async function documentHtml(page: Page): Promise<string> {
  return page.evaluate(() => document.documentElement.outerHTML);
}

export async function scrollThrough(page: Page): Promise<void> {
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  for (let y = 0; y < height; y += 600) {
    await page.evaluate((top) => window.scrollTo(0, top), y);
    await page.waitForTimeout(40);
  }
  await page.evaluate(() => window.scrollTo(0, 0));
}

// ---------- IndexedDB (read only) ----------

export async function readTable(page: Page, table: string): Promise<Record<string, unknown>[]> {
  const rows = await page.evaluate(async (name: string) => {
    const dbs = await indexedDB.databases();
    if (!dbs.some((d) => d.name === 'llm-learning')) return [] as unknown[];
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open('llm-learning');
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    try {
      if (!db.objectStoreNames.contains(name)) return [] as unknown[];
      return await new Promise<unknown[]>((resolve, reject) => {
        const req = db.transaction(name, 'readonly').objectStore(name).getAll();
        req.onsuccess = () => resolve(req.result as unknown[]);
        req.onerror = () => reject(req.error);
      });
    } finally {
      db.close();
    }
  }, table);
  return rows as Record<string, unknown>[];
}

const ladderSchema = z.object({
  deriveCompleted: z.boolean(),
  implementPassRate: z.number(),
  debugCorrectCount: z.number(),
  debugTotalCount: z.number(),
  estimatePassed: z.boolean(),
  defendWritten: z.boolean(),
  quizScore: z.number(),
});
const progressRowSchema = z.object({
  moduleId: z.string(),
  state: z.string(),
  enteredAtMs: z.number().nullable(),
  ladder: ladderSchema,
  updatedAtMs: z.number(),
});
export type ProgressRow = z.infer<typeof progressRowSchema>;

export async function getProgress(page: Page, moduleId: string): Promise<ProgressRow | null> {
  const rows = await readTable(page, 'moduleProgress');
  const row = rows.find((r) => r['moduleId'] === moduleId);
  return row === undefined ? null : progressRowSchema.parse(row);
}

export async function expectProgress(
  page: Page,
  moduleId: string,
  check: (row: ProgressRow | null) => boolean,
  label: string,
): Promise<void> {
  await expect
    .poll(async () => check(await getProgress(page, moduleId)), { timeout: 20_000, message: label })
    .toBe(true);
}

// ---------- export and import ----------

export async function exportJson(page: Page): Promise<string> {
  await page.goto('progress');
  const trigger = page.getByTestId('export-json');
  await hydrated(trigger);
  const [download] = await Promise.all([page.waitForEvent('download'), trigger.click()]);
  const stream = await download.createReadStream();
  const chunks: Uint8Array[] = [];
  for await (const chunk of stream as AsyncIterable<Uint8Array | string>) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk) : chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

export async function importText(page: Page, text: string): Promise<'ok' | 'error'> {
  await page.goto('progress');
  const input = page.getByTestId('import-file');
  await hydrated(input);
  await input.setInputFiles({ name: 'backup.json', mimeType: 'application/json', buffer: Buffer.from(text, 'utf8') });
  const status = page.getByTestId('import-status');
  await expect(status).toHaveAttribute('data-status', /^(ok|error)$/, { timeout: 30_000 });
  return (await status.getAttribute('data-status')) === 'ok' ? 'ok' : 'error';
}

// ---------- prediction gates ----------

export type Direction = 'a-greater' | 'b-greater' | 'equal';
export interface GateResult {
  experimentId: string;
  aValue: string;
  bValue: string;
  direction: string;
  predictedAt: number;
  revealedAt: number;
}

export async function expectGateClosed(gate: Locator): Promise<string> {
  await expect(gate).toBeVisible();
  const experimentId = (await gate.getAttribute('data-experiment-id')) ?? '';
  expect(experimentId, 'gate needs data-experiment-id').not.toBe('');
  await expect(gate.getByTestId('experiment-result')).toHaveCount(0);
  const a = JSON.parse((await gate.getByTestId('prediction-setting-a').getAttribute('data-setting')) ?? 'null') as unknown;
  const b = JSON.parse((await gate.getByTestId('prediction-setting-b').getAttribute('data-setting')) ?? 'null') as unknown;
  expect(a !== null && typeof a === 'object' && !Array.isArray(a), 'setting a is an object').toBe(true);
  expect(b !== null && typeof b === 'object' && !Array.isArray(b), 'setting b is an object').toBe(true);
  const ao = a as Record<string, unknown>;
  const bo = b as Record<string, unknown>;
  const keys = new Set([...Object.keys(ao), ...Object.keys(bo)]);
  const differing = [...keys].filter((k) => JSON.stringify(ao[k]) !== JSON.stringify(bo[k]));
  expect(differing.length, 'settings differ in at least one key').toBeGreaterThanOrEqual(1);
  await expect(gate.locator('[data-direction], [data-setting-a-value], [data-setting-b-value]')).toHaveCount(0);
  return experimentId;
}

export async function submitPrediction(gate: Locator, text: string, choice: Direction): Promise<GateResult> {
  const experimentId = (await gate.getAttribute('data-experiment-id')) ?? '';
  await typeInto(gate.getByTestId('prediction-text'), text);
  await gate.getByTestId(`prediction-choice-${choice}`).click();
  await gate.getByTestId('prediction-submit').click();
  const res = gate.getByTestId('experiment-result');
  await expect(res).toBeVisible({ timeout: 30_000 });
  const aValue = (await res.getAttribute('data-setting-a-value')) ?? '';
  const bValue = (await res.getAttribute('data-setting-b-value')) ?? '';
  const direction = (await res.getAttribute('data-direction')) ?? '';
  const predictedAt = await numAttr(res, 'data-predicted-at');
  const revealedAt = await numAttr(res, 'data-revealed-at');
  expect(aValue.length, 'a value has 4 significant digits').toBeGreaterThanOrEqual(5);
  expect(bValue.length, 'b value has 4 significant digits').toBeGreaterThanOrEqual(5);
  expect(predictedAt).toBeLessThanOrEqual(revealedAt);
  const a = Number(aValue);
  const b = Number(bValue);
  expect(Number.isFinite(a) && Number.isFinite(b)).toBe(true);
  expect(direction).toBe(a > b ? 'a-greater' : a < b ? 'b-greater' : 'equal');
  return { experimentId, aValue, bValue, direction, predictedAt, revealedAt };
}

export function leakNeedles(results: readonly GateResult[]): string[] {
  const needles: string[] = [];
  for (const r of results) {
    for (const v of [r.aValue, r.bValue]) {
      needles.push(v, Number(v).toFixed(6));
    }
  }
  return needles;
}

export async function expectNoLeak(page: Page, needles: readonly string[]): Promise<void> {
  const html = await documentHtml(page);
  for (const n of needles) {
    expect(html.includes(n), `result value ${n} must not be in the DOM before the prediction`).toBe(false);
  }
}

export async function expectGateLocked(page: Page, gate: Locator, result: GateResult): Promise<void> {
  const submit = gate.getByTestId('prediction-submit');
  if ((await submit.count()) > 0) await expect(submit).toBeDisabled();
  await expect
    .poll(async () => (await readTable(page, 'predictionLogs')).filter((r) => r['experimentId'] === result.experimentId).length, {
      message: 'one predictionLogs row per experiment',
    })
    .toBe(1);
  const row = (await readTable(page, 'predictionLogs')).find((r) => r['experimentId'] === result.experimentId);
  expect(row?.['predictedAt']).toBe(result.predictedAt);
  expect(row?.['revealedAt']).toBe(result.revealedAt);
}
