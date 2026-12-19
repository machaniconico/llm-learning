import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import {
  completeDerive,
  loadQuiz,
  M3_PATH,
  readStore,
  storeNames,
} from "./support";

test.use({ viewport: { width: 1440, height: 900 } });

const TABLES = [
  "moduleProgress",
  "quizAttempts",
  "exerciseAttempts",
  "codeDrafts",
  "labProgress",
  "predictionLogs",
  "reviewCards",
  "reviewEvents",
  "capstoneSubmissions",
  "settings",
  "meta",
];

interface Backup {
  schemaVersion: number;
  tables: Record<string, Record<string, unknown>[]>;
}

async function exportBackup(page: Page): Promise<string> {
  await page.goto("progress");
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByTestId("export-json").click(),
  ]);
  const file = await download.path();
  return readFileSync(file, "utf8");
}

async function importText(page: Page, text: string) {
  await page.goto("progress");
  await page.getByTestId("import-file").setInputFiles({
    name: "backup.json",
    mimeType: "application/json",
    buffer: Buffer.from(text, "utf8"),
  });
}

test.describe("Progress survives reloads", () => {
  test("creates the eleven Dexie stores", async ({ page }) => {
    await page.goto(M3_PATH);
    await expect.poll(async () => (await storeNames(page)).slice().sort()).toEqual([...TABLES].sort());
  });

  test("restores the in-progress state after a reload", async ({ page }) => {
    await page.goto(M3_PATH);
    const node = page.locator('[data-testid="sidebar-tree"] [data-node-id="M3-ATTN"]');
    await expect(node).toHaveAttribute("data-state-dot", "not-started");
    await completeDerive(page);
    await expect(node).toHaveAttribute("data-state-dot", "in-progress");
    await page.reload();
    await expect(node).toHaveAttribute("data-state-dot", "in-progress");
    const rows = await readStore(page, "moduleProgress");
    expect(rows.map((row) => row.moduleId)).toContain("M3-ATTN");
    expect(rows.find((row) => row.moduleId === "M3-ATTN")?.state).toBe("in_progress");
  });

  test("restores the lab position after a reload", async ({ page }) => {
    await page.goto(M3_PATH);
    await page.getByTestId("rope-m-slider").focus();
    await page.keyboard.press("End");
    await expect(page.getByTestId("rope-m-slider")).toHaveAttribute("aria-valuenow", "512");
    await expect
      .poll(async () => (await readStore(page, "labProgress")).length)
      .toBeGreaterThan(0);
    await page.reload();
    await expect(page.getByTestId("rope-m-slider")).toHaveAttribute("aria-valuenow", "512");
  });
});

test.describe("JSON export and import (AC-G-12)", () => {
  test("round trips byte for byte and replaces local data", async ({ page }) => {
    await page.goto(M3_PATH);
    await completeDerive(page);

    const exported = await exportBackup(page);
    const parsed = JSON.parse(exported) as Backup;
    expect(parsed.schemaVersion).toBe(1);
    expect(Object.keys(parsed.tables)).toEqual(TABLES);
    expect(parsed.tables.moduleProgress?.some((row) => row.moduleId === "M3-ATTN")).toBe(true);

    const promoted = structuredClone(parsed);
    const row = promoted.tables.moduleProgress?.find((r) => r.moduleId === "M3-ATTN");
    expect(row).toBeDefined();
    if (row) {
      row.state = "passed";
      row.enteredAtMs = 1_700_000_000_000;
    }
    if (row === undefined) {
      throw new Error("M3-ATTN row is missing from the export");
    }

    // X2: a passed row that carries derive-only ladder evidence is inconsistent and must be rejected.
    const inconsistentText = JSON.stringify(promoted);
    await importText(page, inconsistentText);
    await expect(page.getByTestId("import-status")).toHaveAttribute("data-status", "error");
    expect(await exportBackup(page)).toBe(exported);

    // M3 declares two debug cases; the ladder needs every one answered correctly.
    await page.goto(M3_PATH);
    const debugCases = page.getByTestId("debug-case");
    await expect(debugCases.first()).toBeAttached();
    const debugTotalCount = await debugCases.count();
    expect(debugTotalCount).toBe(2);

    // Valid ladder: assign onto existing keys in exported order, append absent keys in LadderEvidence order.
    const existingLadder: unknown = row.ladder;
    const ladder: Record<string, unknown> =
      typeof existingLadder === "object" && existingLadder !== null && !Array.isArray(existingLadder)
        ? { ...(existingLadder as Record<string, unknown>) }
        : {};
    ladder.deriveCompleted = true;
    ladder.implementPassRate = 1;
    ladder.debugCorrectCount = debugTotalCount;
    ladder.debugTotalCount = debugTotalCount;
    ladder.estimatePassed = true;
    ladder.defendWritten = true;
    ladder.quizScore = 1;
    row.ladder = ladder;

    const promotedText = JSON.stringify(promoted);
    await importText(page, promotedText);
    await expect(page.getByTestId("import-status")).toHaveAttribute("data-status", "ok");

    const again = JSON.parse(await exportBackup(page)) as Backup;
    expect(again).toEqual(promoted);
    expect(JSON.stringify(again)).toBe(JSON.stringify(promoted));

    await page.goto(M3_PATH);
    await expect(
      page.locator('[data-testid="sidebar-tree"] [data-node-id="M3-ATTN"]'),
    ).toHaveAttribute("data-state-dot", "passed");
  });

  test("rejects corrupted or mismatched files and keeps the existing data", async ({ page }) => {
    await page.goto(M3_PATH);
    await completeDerive(page);
    const before = await exportBackup(page);

    const good = JSON.parse(before) as Backup;
    const attempts: string[] = [
      before.slice(0, Math.floor(before.length / 2)),
      "not json",
      JSON.stringify({ ...good, schemaVersion: 2 }),
      JSON.stringify({ schemaVersion: 1, tables: { moduleProgress: [] } }),
      JSON.stringify({
        ...good,
        tables: {
          ...good.tables,
          moduleProgress: [{ moduleId: "M3-ATTN", state: "bogus" }],
        },
      }),
    ];
    for (const text of attempts) {
      await importText(page, text);
      await expect(page.getByTestId("import-status")).toHaveAttribute("data-status", "error");
      expect(await exportBackup(page)).toBe(before);
    }
  });
});

test.describe("Quiz results feed the SRS queue", () => {
  test("registers unsure answers, shows them as due later, and records reviews", async ({ page }) => {
    const quiz = loadQuiz();
    await page.goto(M3_PATH);
    await expect(page.getByTestId("srs-badge")).toHaveText("Review: 0");

    for (const [index, item] of quiz.items.entries()) {
      const block = page.locator(`[data-testid="quiz-item"][data-item-id="${item.id}"]`);
      await block.scrollIntoViewIfNeeded();
      await block.locator(`input[type="radio"][value="${item.correctChoiceId}"]`).check();
      const confidence = index === 0 ? "unsure" : "sure";
      await block.locator(`input[name="confidence-${item.id}"][value="${confidence}"]`).check();
    }
    await page.getByTestId("quiz-submit").click();
    const result = page.getByTestId("quiz-result");
    await expect(result).toHaveAttribute("data-passed", "true");
    expect(Number(await result.getAttribute("data-score"))).toBe(1);

    const cards = await readStore(page, "reviewCards");
    expect(cards.length).toBe(1);
    expect(cards[0]?.source).toBe("quiz");
    expect((await readStore(page, "quizAttempts")).length).toBe(1);

    await page.clock.setFixedTime(Date.now() + 2 * 24 * 60 * 60 * 1000);
    await page.goto("review");
    await expect(page.getByTestId("srs-badge")).toHaveText("Review: 1");
    await expect(page.getByTestId("review-card")).toHaveCount(1);

    await page.keyboard.press("3");
    await expect(page.getByTestId("review-card")).toHaveCount(0);
    await expect(page.getByTestId("review-empty")).toBeVisible();
    await expect(page.getByTestId("srs-badge")).toHaveText("Review: 0");
    const events = await readStore(page, "reviewEvents");
    expect(events.length).toBe(1);
    expect(events[0]?.rating).toBe("good");
  });

  test("queues wrong answers and fails the 80 percent gate", async ({ page }) => {
    const quiz = loadQuiz();
    await page.goto(M3_PATH);
    for (const item of quiz.items) {
      const block = page.locator(`[data-testid="quiz-item"][data-item-id="${item.id}"]`);
      await block.scrollIntoViewIfNeeded();
      const wrong = item.choices.find((choice) => choice.id !== item.correctChoiceId);
      await block.locator(`input[type="radio"][value="${wrong?.id}"]`).check();
      await block.locator(`input[name="confidence-${item.id}"][value="sure"]`).check();
    }
    await page.getByTestId("quiz-submit").click();
    await expect(page.getByTestId("quiz-result")).toHaveAttribute("data-passed", "false");
    expect((await readStore(page, "reviewCards")).length).toBe(quiz.items.length);
  });
});
