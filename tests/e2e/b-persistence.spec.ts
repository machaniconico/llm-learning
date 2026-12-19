import { expect, test, type Page } from '@playwright/test';
import {
  DESKTOP,
  MODULES,
  at,
  exportJson,
  getProgress,
  hydrated,
  importText,
  loadDiagnostic,
  newProfile,
  readTable,
} from '../helpers/b-flow';
import { doDerive, fillCapstone, validCapstone } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

interface Backup {
  schemaVersion: number;
  tables: Record<string, Record<string, unknown>[]>;
}

function parseBackup(text: string): Backup {
  const raw = JSON.parse(text) as unknown;
  if (raw === null || typeof raw !== 'object') throw new Error('backup is not an object');
  const obj = raw as Backup;
  expect(obj.schemaVersion).toBe(1);
  return obj;
}

async function submitDiagnosticWithStartM4(page: Page): Promise<void> {
  const questions = loadDiagnostic();
  await page.goto('diagnostic');
  const used: Record<string, number> = {};
  for (const q of questions) {
    const no = /^M(\d)/.exec(q.moduleId)?.[1] ?? '0';
    const idx = used[no] ?? 0;
    used[no] = idx + 1;
    const needed: Record<string, number> = { '1': 3, '2': 2, '3': 3, '4': 2 };
    const wantCorrect = no in needed ? idx < (needed[no] ?? 0) : true;
    const index = wantCorrect ? q.correctIndex : (q.correctIndex + 1) % q.choices.length;
    const item = page.locator(`[data-testid="diagnostic-item"][data-item-id="${q.id}"]`);
    await hydrated(item);
    await item.locator(`input[type="radio"][name="diag-${q.id}"][value="${index}"]`).check();
  }
  await page.getByTestId('diagnostic-submit').click();
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M4-GPT');
}

test('AC-G-12: progress survives a reload and the sidebar dot follows it', async ({ page }) => {
  await page.goto('learn/m1-autograd');
  await doDerive(page, 'm1-autograd');
  await page.reload();
  await expect.poll(async () => (await getProgress(page, 'M1-AUTOGRAD'))?.state).toBe('in_progress');
  await expect(page.locator('[role="treeitem"][data-module-id="M1-AUTOGRAD"]')).toHaveAttribute('data-state-dot', 'in-progress');
  await expect(page.locator('[role="treeitem"][data-module-id="M2-BPE"]')).toHaveAttribute('data-state-dot', 'not-started');
});

test('AC-G-12: export, import, export is byte-equal with diagnostic, capstone and progress rows', async ({ page, browser }) => {
  test.setTimeout(240_000);
  await submitDiagnosticWithStartM4(page);
  await page.goto('learn/m1-autograd');
  await doDerive(page, 'm1-autograd');
  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));
  await fillCapstone(page, validCapstone(), true);
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');

  const first = await exportJson(page);
  const backup = parseBackup(first);
  expect(backup.tables['quizAttempts']?.some((r) => r['moduleId'] === 'DIAGNOSTIC' && r['quizId'] === 'diagnostic-30q')).toBe(true);
  expect(backup.tables['meta']?.some((r) => r['key'] === 'diagnostic.start' && r['value'] === 'M4-GPT')).toBe(true);
  expect(backup.tables['capstoneSubmissions']).toHaveLength(1);
  expect(backup.tables['moduleProgress']?.some((r) => r['moduleId'] === 'M1-AUTOGRAD' && r['state'] === 'in_progress')).toBe(true);
  expect(backup.tables['predictionLogs']?.length).toBeGreaterThanOrEqual(1);

  const ctx = await newProfile(browser);
  try {
    const p2 = await ctx.newPage();
    expect(await importText(p2, first)).toBe('ok');
    expect(await exportJson(p2)).toBe(first);
    await p2.goto('capstone');
    await expect(p2.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
    await p2.goto('./');
    await expect(p2.getByTestId('resume-link')).toHaveAttribute('href', '/llm-learning/learn/m1-autograd');
    await expect(p2.locator('[role="treeitem"][data-module-id="M1-AUTOGRAD"]')).toHaveAttribute('data-state-dot', 'in-progress');
  } finally {
    await ctx.close();
  }
});

test('AC-G-12: broken, wrong-version, unknown-table and ill-typed backups are rejected and change nothing', async ({ page }) => {
  await page.goto('learn/m1-autograd');
  await doDerive(page, 'm1-autograd');
  const before = await exportJson(page);
  const base = parseBackup(before);
  const variants: Record<string, string> = {
    'invalid json': before.slice(0, Math.floor(before.length / 2)),
    'schema version 2': JSON.stringify({ ...base, schemaVersion: 2 }),
    'unknown table': JSON.stringify({ ...base, tables: { ...base.tables, notATable: [] } }),
    'missing table': JSON.stringify({ ...base, tables: Object.fromEntries(Object.entries(base.tables).filter(([k]) => k !== 'settings')) }),
    'ill-typed state': JSON.stringify({
      ...base,
      tables: {
        ...base.tables,
        moduleProgress: [{ moduleId: 'M2-BPE', state: 'weird', enteredAtMs: null, ladder: {}, updatedAtMs: 1 }],
      },
    }),
  };
  for (const [name, text] of Object.entries(variants)) {
    expect(await importText(page, text), name).toBe('error');
    expect(await exportJson(page), `${name} leaves the database unchanged`).toBe(before);
  }
});

const FULL_LADDER = {
  deriveCompleted: true,
  implementPassRate: 1,
  debugCorrectCount: 3,
  debugTotalCount: 3,
  estimatePassed: true,
  defendWritten: true,
  quizScore: 1,
};

function progressRow(moduleId: string, state: string, ladder: Record<string, unknown>): Record<string, unknown> {
  return { moduleId, state, enteredAtMs: state === 'in_progress' ? null : 1_760_000_000_000, ladder, updatedAtMs: 1_760_000_000_000 };
}

test('X2: a passed row without a finished ladder is refused for all eight modules, a complete one is accepted', async ({ page }) => {
  test.setTimeout(240_000);
  await page.goto('progress');
  const base = parseBackup(await exportJson(page));
  const withRows = (rows: Record<string, unknown>[]): string =>
    JSON.stringify({ ...base, tables: { ...base.tables, moduleProgress: rows } });
  const incomplete = { ...FULL_LADDER, quizScore: 0.5 };
  for (const m of MODULES) {
    const before = await exportJson(page);
    for (const state of ['passed', 'retained', 'mastered']) {
      expect(await importText(page, withRows([progressRow(m.id, state, incomplete)])), `${m.id} ${state}`).toBe('error');
    }
    expect(await exportJson(page), `${m.id} refusal leaves the database unchanged`).toBe(before);
    expect(await importText(page, withRows([progressRow(m.id, 'in_progress', { ...incomplete, quizScore: 0.9 })])), `${m.id} in_progress`).toBe('ok');
    expect((await getProgress(page, m.id))?.state).toBe('in_progress');
    expect(await importText(page, withRows([progressRow(m.id, 'passed', FULL_LADDER)])), `${m.id} complete`).toBe('ok');
  }
  const all = MODULES.map((m) => progressRow(m.id, 'passed', FULL_LADDER));
  expect(await importText(page, withRows(all))).toBe('ok');
  await page.goto('./');
  for (const m of MODULES) {
    await expect(page.locator(`[role="treeitem"][data-module-id="${m.id}"]`)).toHaveAttribute('data-state-dot', 'passed');
  }
});

test('D6: a stored capstone report that fails the schema shows an error state without crashing', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('progress');
  const base = parseBackup(await exportJson(page));
  const bad = { id: 1, submittedAtMs: 1_760_000_000_000, report: { lossCurve: 'not an array', estimate: -1 } };
  const text = JSON.stringify({ ...base, tables: { ...base.tables, capstoneSubmissions: [bad] } });
  expect(await importText(page, text)).toBe('ok');
  await page.goto('capstone');
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'invalid-stored');
  await expect(page.getByTestId('capstone-stored-error')).toBeVisible();
  await expect(page.getByTestId('capstone-submit')).toBeVisible();
  await expect(page.getByTestId('capstone-loss-curve')).toBeEditable();
  expect(errors).toEqual([]);
  const rows = await readTable(page, 'capstoneSubmissions');
  expect(rows).toHaveLength(1);
  expect(at(rows, 0)['report']).toEqual(bad.report);
});
