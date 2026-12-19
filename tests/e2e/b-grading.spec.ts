import { expect, test } from '@playwright/test';
import { DESKTOP, MODULES, at, loadExercise, readTable } from '../helpers/b-flow';
import { gradeCode, runPython, setEditorCode } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

for (const mod of MODULES) {
  test(`AC-G-05 ${mod.slug}: reference grades identically 3 times, starter and mutant fail, runner recovers`, async ({ page }) => {
    test.setTimeout(300_000);
    const ex = loadExercise(mod.slug);
    expect(ex.mutants.length, 'at least 5 shipped mutants').toBeGreaterThanOrEqual(5);
    await page.goto(`learn/${mod.slug}`);
    await expect(page.getByTestId('python-runner-frame')).toHaveCount(0);

    const starter = await gradeCode(page, ex.starterCode);
    expect(starter.grade?.allPassed ?? false, 'starter code fails').toBe(false);

    const mutant = await gradeCode(page, at(ex.mutants, 0, 'mutant').code);
    expect(mutant.grade, 'mutant is importable and graded').not.toBeNull();
    expect(mutant.grade?.allPassed, 'first mutant is killed').toBe(false);

    await setEditorCode(page, ex.referenceSolution);
    const runs = [] as NonNullable<Awaited<ReturnType<typeof runPython>>['grade']>[];
    for (let i = 0; i < 3; i += 1) {
      const r = await runPython(page, 'python-grade', 60_000);
      expect(r.grade, `reference run ${i + 1} reports a grade`).not.toBeNull();
      if (r.grade !== null) runs.push(r.grade);
    }
    expect(runs).toHaveLength(3);
    const first = at(runs, 0, 'run');
    expect(first.allPassed).toBe(true);
    expect(first.passed).toBe(first.total);
    expect(first.total, 'at least 8 hidden tests').toBeGreaterThanOrEqual(8);
    expect(runs[1]).toEqual(first);
    expect(runs[2]).toEqual(first);
    await expect(page.getByTestId('grade-result')).toHaveAttribute('data-all-passed', 'true');
    await expect(page.getByTestId('python-runner-frame')).toHaveAttribute('sandbox', 'allow-scripts');

    await expect
      .poll(
        async () =>
          (await readTable(page, 'exerciseAttempts')).filter(
            (r) => r['exerciseId'] === ex.id && r['passedTests'] === r['totalTests'],
          ).length,
        { message: 'full-pass attempts are stored' },
      )
      .toBeGreaterThanOrEqual(1);

    await setEditorCode(page, 'while True:\n    pass\n');
    const loop = await runPython(page, 'python-run', 60_000);
    expect(loop.status).toBe('timeout');

    const again = await gradeCode(page, ex.referenceSolution, 90_000);
    expect(again.grade, 'a fresh worker grades after a timeout').toEqual(first);

    const filler = `# ${'x'.repeat(97)}\n`.repeat(700);
    await setEditorCode(page, `${filler}print("big")\n`.slice(0, 80_000));
    const status = page.getByTestId('python-status');
    await page.getByTestId('python-run').click();
    await expect(status).toHaveAttribute('data-status', 'error', { timeout: 15_000 });
    await expect(status).toHaveAttribute('data-error-code', 'CODE_TOO_LARGE');

    await setEditorCode(page, 'print("ok")\n');
    const ok = await runPython(page, 'python-run', 60_000);
    expect(ok.status).toBe('success');
    expect(ok.errorCode, 'success carries no error code').toBeNull();
    await expect(page.getByTestId('python-output')).toContainText('ok');
  });
}

test('R: a syntax error and a raised exception are reported without progress or a crash', async ({ page }) => {
  test.setTimeout(240_000);
  const mod = at(MODULES, 0, 'module');
  const ex = loadExercise(mod.slug);
  await page.goto(`learn/${mod.slug}`);
  const bad = await gradeCode(page, 'def broken(:\n    pass\n');
  expect(bad.grade?.allPassed ?? false).toBe(false);
  const raised = await gradeCode(page, 'raise ValueError("boom")\n');
  expect(raised.grade?.allPassed ?? false).toBe(false);
  const good = await gradeCode(page, ex.referenceSolution, 90_000);
  expect(good.grade?.allPassed).toBe(true);
  const rows = await readTable(page, 'exerciseAttempts');
  expect(rows.filter((r) => r['passedTests'] === r['totalTests'] && Number(r['totalTests']) > 0).length).toBeGreaterThanOrEqual(1);
});
