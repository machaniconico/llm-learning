import { expect, test, type Page } from "@playwright/test";
import {
  expectStatus,
  loadExercise,
  openExercise,
  originOf,
  pasteIntoEditor,
  runPython,
  watchExternalRequests,
} from "./support";

test.use({ viewport: { width: 1440, height: 900 } });
test.setTimeout(240_000);

const exercise = loadExercise();

async function warmUp(page: Page) {
  await runPython(page, "print('warm')");
  await expectStatus(page, "success", 120_000);
}

async function gradeCode(page: Page, code: string) {
  await pasteIntoEditor(page, code);
  await page.getByTestId("python-grade").click();
  await expect(page.getByTestId("python-status")).not.toHaveAttribute("data-status", "running", {
    timeout: 60_000,
  });
  const result = page.getByTestId("grade-result");
  await expect(result).toBeVisible();
  return {
    passed: Number(await result.getAttribute("data-passed")),
    total: Number(await result.getAttribute("data-total")),
    all: await result.getAttribute("data-all-passed"),
    durationMs: Number(await result.getAttribute("data-duration-ms")),
  };
}

test.describe("Pyodide runner: isolation and lazy loading", () => {
  test("loads nothing from Pyodide until the first run, then runs inside a sandboxed iframe", async ({ page, baseURL }) => {
    const external = watchExternalRequests(page, originOf(baseURL));
    const urls: string[] = [];
    page.on("request", (request) => urls.push(request.url()));
    await openExercise(page);
    await expect(page.getByTestId("python-runner-frame")).toHaveCount(0);
    expect(urls.filter((url) => /pyodide/i.test(url))).toEqual([]);

    await runPython(page, "print('hello from python')");
    await expectStatus(page, "success", 120_000);
    await expect(page.getByTestId("python-output")).toContainText("hello from python");

    const frame = page.getByTestId("python-runner-frame");
    await expect(frame).toHaveCount(1);
    const sandbox = await frame.getAttribute("sandbox");
    expect((sandbox ?? "").split(/\s+/).filter(Boolean)).toEqual(["allow-scripts"]);
    expect(await frame.getAttribute("src")).toMatch(/^\/llm-learning\/runner\/index\.html/);
    expect(urls.some((url) => /\/llm-learning\/runner\//.test(url))).toBe(true);
    expect(external).toEqual([]);
  });

  test("cannot reach the parent document or the app's IndexedDB", async ({ page }) => {
    await openExercise(page);
    await warmUp(page);
    const runner = page.frames().find((f) => /\/runner\//.test(f.url()));
    expect(runner).toBeDefined();
    const probe = await runner?.evaluate(async () => {
      const outcome: Record<string, string> = {};
      try {
        outcome.parent = String(window.parent.document.title);
      } catch (error) {
        outcome.parent = (error as Error).name;
      }
      try {
        const databases = await indexedDB.databases();
        outcome.databases = databases.map((d) => d.name).join(",");
      } catch (error) {
        outcome.databases = (error as Error).name;
      }
      try {
        outcome.open = String(indexedDB.open("llm-learning").readyState);
      } catch (error) {
        outcome.open = (error as Error).name;
      }
      try {
        outcome.storage = String(window.localStorage.length);
      } catch (error) {
        outcome.storage = (error as Error).name;
      }
      try {
        outcome.cookie = document.cookie === "" ? "empty" : "visible";
      } catch (error) {
        outcome.cookie = (error as Error).name;
      }
      return outcome;
    });
    expect(probe?.parent).toBe("SecurityError");
    expect(probe?.databases ?? "").not.toContain("llm-learning");
    expect(probe?.storage).toBe("SecurityError");
    expect(["SecurityError", "empty"]).toContain(probe?.cookie);
  });

  test("ignores forged and malformed messages", async ({ page }) => {
    await openExercise(page);
    await warmUp(page);
    const runner = page.frames().find((f) => /\/runner\//.test(f.url()));
    await runner?.evaluate(() => {
      window.parent.postMessage(
        { type: "result", requestId: 987654, mode: "run", ok: true, stdout: "FORGED", stderr: "", durationMs: 1 },
        "*",
      );
      window.parent.postMessage("garbage", "*");
      window.parent.postMessage({ type: "result", extra: true }, "*");
    });
    await page.evaluate(() => {
      const frame = document.querySelector('[data-testid="python-runner-frame"]') as HTMLIFrameElement;
      frame.contentWindow?.postMessage("garbage", "*");
      frame.contentWindow?.postMessage({ type: "run", evil: 1 }, "*");
    });
    await page.waitForTimeout(500);
    await expect(page.getByTestId("python-output")).not.toContainText("FORGED");
    await runPython(page, "print('still fine')");
    await expectStatus(page, "success");
    await expect(page.getByTestId("python-output")).toContainText("still fine");
  });
});

test.describe("Pyodide runner: correct, wrong and failing code", () => {
  test("grades the reference solution 100 percent, three times identically (AC-G-05, AC-G-06)", async ({ page }) => {
    await openExercise(page);
    const seen: string[] = [];
    for (let i = 0; i < 3; i += 1) {
      const out = await gradeCode(page, exercise.referenceSolution);
      expect(out.total).toBeGreaterThanOrEqual(8);
      expect(out.passed).toBe(out.total);
      expect(out.all).toBe("true");
      expect(out.durationMs).toBeLessThan(10_000);
      seen.push(`${out.passed}/${out.total}`);
      await expectStatus(page, "success");
    }
    expect(new Set(seen).size).toBe(1);
  });

  test("rejects the starter code and every shipped mutant", async ({ page }) => {
    await openExercise(page);
    const starter = await gradeCode(page, exercise.starterCode);
    expect(starter.all).toBe("false");
    for (const mutant of exercise.mutants) {
      const out = await gradeCode(page, mutant.code);
      expect(out.all, mutant.id).toBe("false");
      expect(out.passed, mutant.id).toBeLessThan(out.total);
    }
    await expectStatus(page, "failed");
  });

  test("shows a Python exception without breaking the runner", async ({ page }) => {
    await openExercise(page);
    await runPython(page, "raise ValueError('boom from learner')");
    await expectStatus(page, "failed", 120_000);
    await expect(page.getByTestId("python-output")).toContainText("boom from learner");
    await runPython(page, "print(6 * 7)");
    await expectStatus(page, "success");
    await expect(page.getByTestId("python-output")).toContainText("42");
  });
});

test.describe("Pyodide runner: infinite loops, stop and recovery", () => {
  test("terminates `while True` at about 5000 ms and reruns on a fresh worker", async ({ page }) => {
    await openExercise(page);
    await warmUp(page);
    await pasteIntoEditor(page, "while True:\n    pass\n");
    const started = Date.now();
    await page.getByTestId("python-run").click();
    await expectStatus(page, "running", 5_000);
    await expectStatus(page, "timeout", 15_000);
    const elapsed = Date.now() - started;
    expect(elapsed).toBeGreaterThanOrEqual(4_800);
    expect(elapsed).toBeLessThan(10_000);

    await page.getByTestId("theme-toggle").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");

    await runPython(page, "print('recovered', 2 + 2)");
    await expectStatus(page, "success", 120_000);
    await expect(page.getByTestId("python-output")).toContainText("recovered 4");
  });

  test("stops a running program when the stop button is pressed", async ({ page }) => {
    await openExercise(page);
    await warmUp(page);
    await pasteIntoEditor(page, "while True:\n    pass\n");
    await page.getByTestId("python-run").click();
    await expectStatus(page, "running", 5_000);
    const started = Date.now();
    await page.getByTestId("python-stop").click();
    await expectStatus(page, "stopped", 3_000);
    expect(Date.now() - started).toBeLessThan(3_000);
    await runPython(page, "print('after stop')");
    await expectStatus(page, "success", 120_000);
    await expect(page.getByTestId("python-output")).toContainText("after stop");
  });

  test("survives rapid repeated clicks and shows only the latest result", async ({ page }) => {
    await openExercise(page);
    await warmUp(page);
    await pasteIntoEditor(page, "print('burst')");
    const run = page.getByTestId("python-run");
    for (let i = 0; i < 5; i += 1) {
      await run.click({ force: true, noWaitAfter: true });
    }
    await expectStatus(page, "success", 60_000);
    const output = (await page.getByTestId("python-output").textContent()) ?? "";
    expect(output.trim()).toBe("burst");
  });
});

test.describe("Pyodide runner: resource budgets", () => {
  test("rejects code above 64 KiB before running it", async ({ page }) => {
    await openExercise(page);
    await warmUp(page);
    await pasteIntoEditor(page, `#${"a".repeat(65_536)}`);
    await page.getByTestId("python-run").click();
    await expectStatus(page, "error", 10_000);
    await expect(page.getByTestId("python-status")).toHaveAttribute("data-error-code", "CODE_TOO_LARGE");
  });

  test("rejects more than 32 KiB of output", async ({ page }) => {
    await openExercise(page);
    await warmUp(page);
    await runPython(page, "print('x' * 40000)");
    await expectStatus(page, "error", 30_000);
    await expect(page.getByTestId("python-status")).toHaveAttribute("data-error-code", "OUTPUT_TOO_LARGE");
    await runPython(page, "print('small')");
    await expectStatus(page, "success", 60_000);
  });
});

test.describe("Pyodide runner: load failure and retry", () => {
  test("shows an error when Pyodide cannot load and recovers on retry", async ({ page }) => {
    await page.route(/\/runner\/.*pyodide.*/i, (route) => route.abort());
    await openExercise(page);
    await runPython(page, "print('first try')");
    await expectStatus(page, "error", 90_000);
    await expect(page.getByTestId("python-status")).toHaveAttribute("data-error-code", "LOAD_FAILED");
    await page.getByTestId("theme-toggle").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");

    await page.unroute(/\/runner\/.*pyodide.*/i);
    await page.getByTestId("python-run").click();
    await expectStatus(page, "success", 120_000);
    await expect(page.getByTestId("python-output")).toContainText("first try");
  });
});
