import { expect, test } from '@playwright/test';
import {
  DESKTOP,
  MODULES,
  exportJson,
  getProgress,
  hydrated,
  importText,
  loadDiagnostic,
  newProfile,
  readTable,
} from '../helpers/b-flow';
import { completeModule, fillCapstone, validCapstone } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

test('AC-G-13: a scripted learner finishes diagnostic, M1 to M8 and the capstone with reference solutions', async ({ page, browser }) => {
  test.setTimeout(45 * 60_000);
  const origin = new URL(test.info().project.use.baseURL ?? 'http://127.0.0.1:4321/llm-learning/').origin;
  const foreign: string[] = [];
  const failed: string[] = [];
  const pageErrors: string[] = [];
  page.on('request', (r) => {
    const u = new URL(r.url());
    if (u.protocol === 'data:' || u.protocol === 'blob:' || u.pathname === '/favicon.ico') return;
    if (u.origin !== origin || !u.pathname.startsWith('/llm-learning/')) foreign.push(r.url());
  });
  page.on('response', (r) => {
    if (r.status() >= 400 && !r.url().endsWith('/favicon.ico')) failed.push(`${r.status()} ${r.url()}`);
  });
  page.on('pageerror', (e) => pageErrors.push(e.message));

  // fresh profile, home, diagnostic with every answer wrong and unsure
  await page.goto('./');
  await expect(page.getByTestId('resume-link')).toHaveAttribute('href', '/llm-learning/learn/m3-attention');
  await page.getByTestId('diagnostic-cta').click();
  await expect(page).toHaveURL(/\/diagnostic\/?$/);
  for (const q of loadDiagnostic()) {
    const item = page.locator(`[data-testid="diagnostic-item"][data-item-id="${q.id}"]`);
    await hydrated(item);
    await item.locator(`input[type="radio"][name="diag-${q.id}"][value="${(q.correctIndex + 1) % q.choices.length}"]`).check();
    await item.locator(`input[name="diag-confidence-${q.id}"][value="unsure"]`).check();
  }
  await page.getByTestId('diagnostic-submit').click();
  await expect(page.getByTestId('diagnostic-result')).toHaveAttribute('data-start', 'M1-AUTOGRAD');
  await page.getByTestId('diagnostic-start-link').click();
  await expect(page).toHaveURL(/\/learn\/m1-autograd\/?$/);

  // M1 to M8 in order
  for (const mod of MODULES) {
    await test.step(`module ${mod.id}`, async () => {
      await completeModule(page, mod.slug);
    });
    const done = MODULES.slice(0, MODULES.indexOf(mod) + 1).map((m) => m.id);
    for (const id of done) expect((await getProgress(page, id))?.state, `${id} stays passed`).toBe('passed');
  }

  // capstone
  await page.goto('capstone');
  await hydrated(page.getByTestId('capstone-submit'));
  await fillCapstone(page, validCapstone(), true);
  await page.getByTestId('capstone-submit').click();
  await expect(page.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  await expect.poll(async () => (await readTable(page, 'capstoneSubmissions')).length).toBe(1);

  // final state: eight passed rows with full evidence
  const rows = await readTable(page, 'moduleProgress');
  expect(rows.filter((r) => r['state'] === 'passed')).toHaveLength(8);
  for (const m of MODULES) {
    const row = await getProgress(page, m.id);
    expect(row?.state).toBe('passed');
    expect(row?.ladder.deriveCompleted).toBe(true);
    expect(row?.ladder.implementPassRate).toBe(1);
    expect(row?.ladder.debugTotalCount).toBeGreaterThan(0);
    expect(row?.ladder.debugCorrectCount).toBe(row?.ladder.debugTotalCount);
    expect(row?.ladder.estimatePassed).toBe(true);
    expect(row?.ladder.defendWritten).toBe(true);
    expect(row?.ladder.quizScore).toBeGreaterThanOrEqual(0.8);
  }
  expect((await getProgress(page, 'M1-AUTOGRAD'))?.ladder.debugTotalCount).toBe(3);
  expect((await getProgress(page, 'M5-TRAIN'))?.ladder.debugTotalCount).toBe(6);
  expect((await getProgress(page, 'M5-TRAIN'))?.ladder.debugCorrectCount).toBe(6);
  expect((await getProgress(page, 'M8-EVAL'))?.ladder.debugTotalCount).toBe(10);
  expect((await readTable(page, 'quizAttempts')).filter((r) => r['moduleId'] === 'DIAGNOSTIC')).toHaveLength(1);

  expect(foreign, 'zero external or root-absolute requests during the whole journey').toEqual([]);
  expect(failed, 'no failing response during the journey').toEqual([]);
  expect(pageErrors, 'no uncaught page error').toEqual([]);

  // export then import reproduces the state in a new profile
  const exported = await exportJson(page);
  const ctx = await newProfile(browser);
  try {
    const p2 = await ctx.newPage();
    expect(await importText(p2, exported)).toBe('ok');
    expect(await exportJson(p2)).toBe(exported);
    await p2.goto('./');
    for (const m of MODULES) {
      await expect(p2.locator(`[role="treeitem"][data-module-id="${m.id}"]`)).toHaveAttribute('data-state-dot', 'passed');
    }
    await p2.goto('capstone');
    await expect(p2.getByTestId('capstone-status')).toHaveAttribute('data-state', 'submitted');
  } finally {
    await ctx.close();
  }
});
