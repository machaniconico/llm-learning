// 追補 2 (X1, X3, X5, X6) の E2E。契約は .omc/r3-1a/x-contracts.md。
import { expect, test, type Page } from "@playwright/test";
import {
  EM_DASH,
  M3_PATH,
  collectVisibleStrings,
  expectStatus,
  loadQuiz,
  openExercise,
  readStore,
  runPython,
} from "./support";

const JA = /[\u3040-\u30ff\u3400-\u9fff]/;
const DAY = 86_400_000;
const flat = (x: unknown): number[] =>
  typeof x === "number"
    ? [x]
    : Array.isArray(x)
      ? x.flatMap(flat)
      : x && typeof x === "object"
        ? Object.values(x).flatMap(flat)
        : [];

// ---------------------------------------------------------------- X1
const heatmapKeys = async (page: Page) =>
  ((await page.getByTestId("attention-heatmap").getAttribute("data-input-keys")) ?? "").split(",");
const settingOf = async (page: Page, id: "a" | "b") =>
  JSON.parse((await page.getByTestId(`prediction-setting-${id}`).getAttribute("data-setting")) ?? "null") as Record<
    string,
    unknown
  >;

async function reveal(page: Page) {
  await page.getByTestId("prediction-text").fill("予測を先に書きます。差が出ると考えます。");
  await page.getByTestId("prediction-choice-a-greater").check();
  await page.getByTestId("prediction-submit").click();
  const result = page.getByTestId("experiment-result");
  await expect(result).toBeVisible();
  const a = (await result.getAttribute("data-setting-a-value")) ?? "";
  const b = (await result.getAttribute("data-setting-b-value")) ?? "";
  const direction = (await result.getAttribute("data-direction")) ?? "";
  return { a, b, direction };
}

async function expectSealed(page: Page, sealed: { a: string; b: string }) {
  for (const sel of ["experiment-result"]) await expect(page.getByTestId(sel)).toHaveCount(0);
  for (const attr of ["data-direction", "data-setting-a-value", "data-setting-b-value"]) {
    await expect(page.locator(`[${attr}]`)).toHaveCount(0);
  }
  const text = (await collectVisibleStrings(page)).join("\n");
  for (const raw of [sealed.a, sealed.b]) {
    for (const needle of [raw, Number(raw).toFixed(6)]) expect(text, `結果 ${needle} が送信前に読める`).not.toContain(needle);
  }
}

test("X1: ヒートマップは予測前から使え、予測実験は別入力で結果は送信まで封印される", async ({
  page,
  browser,
  baseURL,
}) => {
  await page.goto(M3_PATH);
  const first = await reveal(page);
  expect(first.a.length, "指標は 4 桁以上の有効数字を持つこと").toBeGreaterThanOrEqual(5);
  expect(first.b.length).toBeGreaterThanOrEqual(5);
  const [a, b] = [Number(first.a), Number(first.b)];
  expect(first.direction).toBe(a > b ? "a-greater" : a < b ? "b-greater" : "equal");

  const ctx = await browser.newContext({ baseURL });
  try {
    const p = await ctx.newPage();
    await p.goto(M3_PATH);
    await expectSealed(p, first);

    // 入力の分離: 2 設定の差分キーはヒートマップの入力に現れない
    const hk = await heatmapKeys(p);
    expect(hk).toEqual(expect.arrayContaining(["tokens", "causal"]));
    const [sa, sb] = [await settingOf(p, "a"), await settingOf(p, "b")];
    const diff = [...new Set([...Object.keys(sa), ...Object.keys(sb)])].filter(
      (k) => JSON.stringify(sa[k]) !== JSON.stringify(sb[k]),
    );
    expect(diff.length).toBeGreaterThan(0);
    for (const k of diff) expect(hk, `差分キー ${k} がヒートマップと共通`).not.toContain(k);

    // ヒートマップとマスクの全操作は予測前でも可能で、何も開示しない
    await p.getByTestId("heatmap-tokens").fill("a b c d");
    const cell = (r: number, c: number) =>
      p.locator(`[data-testid="heatmap-cell"][data-row="${r}"][data-col="${c}"]`);
    await expect(p.getByTestId("heatmap-cell")).toHaveCount(16);
    const toggle = p.getByTestId("mask-causal-toggle");
    for (const on of [true, false, true]) {
      if ((await toggle.getAttribute("aria-checked")) !== String(on)) await toggle.click();
      await expect(toggle).toHaveAttribute("aria-checked", String(on));
      const w = Number(await cell(0, 1).getAttribute("data-weight"));
      if (on) expect(w).toBe(0);
      else expect(w).toBeGreaterThan(0);
      await expectSealed(p, first);
    }
    expect(await readStore(p, "predictionLogs")).toHaveLength(0);

    // 送信後は決定的に同じ値が出る
    expect(await reveal(p)).toEqual(first);
  } finally {
    await ctx.close();
  }
});

// ---------------------------------------------------------------- X3
test("X3: 出力 32768 バイトまで成功、32769 は即時に OUTPUT_TOO_LARGE、TIMEOUT にならず次も成功", async ({
  page,
}) => {
  test.setTimeout(180_000);
  await openExercise(page);
  await runPython(page, 'print("ready")');
  await expectStatus(page, "success", 90_000);

  const status = page.getByTestId("python-status");
  const cases: [number, boolean][] = [
    [20_000, true],
    [32_768, true],
    [32_769, false],
    [32_768, true],
  ];
  for (const [n, ok] of cases) {
    await test.step(`N=${n}`, async () => {
      const started = Date.now();
      await runPython(page, `import os\nos.write(1, b"\\xff" * ${n})`);
      await expectStatus(page, ok ? "success" : "error", 4_500);
      expect(Date.now() - started, "5000ms のタイムアウトより十分早い").toBeLessThan(4_500);
      if (ok) {
        await expect(status).not.toHaveAttribute("data-error-code", /./);
      } else {
        await expect(status).toHaveAttribute("data-error-code", "OUTPUT_TOO_LARGE");
      }
      await expect(status).not.toHaveAttribute("data-status", "timeout");
    });
  }
  await runPython(page, 'print("after")');
  await expectStatus(page, "success", 30_000);
  await expect(page.getByTestId("python-output")).toContainText("after");
});

// ---------------------------------------------------------------- X5
async function freezeTime(page: Page, epochMs: number) {
  await page.addInitScript((t) => {
    const Real = Date;
    const offset = t - Real.now();
    class Fake extends Real {
      constructor(...args: unknown[]) {
        super(...((args.length === 0 ? [Real.now() + offset] : args) as [number]));
      }
      static override now() {
        return Real.now() + offset;
      }
    }
    globalThis.Date = Fake as unknown as DateConstructor;
  }, epochMs);
}

test("X5: 「迷った」1 件は期日前 review-empty、期日後 review-card、採点後は再び review-empty", async ({
  page,
  context,
}) => {
  await page.goto(M3_PATH);
  for (const [idx, item] of loadQuiz().items.entries()) {
    const root = page.locator(`[data-testid="quiz-item"][data-item-id="${item.id}"]`);
    await root.locator(`input[type=radio][value="${item.correctChoiceId}"]`).check();
    await root.locator(`input[name="confidence-${item.id}"][value="${idx === 0 ? "unsure" : "sure"}"]`).check();
  }
  const t0 = Date.now();
  await page.getByTestId("quiz-submit").click();
  await expect.poll(async () => (await readStore(page, "reviewCards")).length).toBe(1);
  const t1 = Date.now();
  const card = (await readStore(page, "reviewCards"))[0];
  expect(card?.["source"]).toBe("quiz");
  const due = Number(card?.["dueAtMs"]);
  expect(due).toBeGreaterThanOrEqual(t0 + DAY);
  expect(due).toBeLessThanOrEqual(t1 + DAY);

  const before = await context.newPage();
  await freezeTime(before, due - 60_000);
  await before.goto("review");
  await expect(before.getByTestId("review-upcoming")).toBeVisible();
  await expect(before.getByTestId("review-empty")).toBeVisible();
  await expect(before.getByTestId("review-card")).toHaveCount(0);

  const after = await context.newPage();
  await freezeTime(after, due + 60_000);
  await after.goto("review");
  await expect(after.getByTestId("review-card")).toHaveCount(1);
  await expect(after.getByTestId("review-card")).toBeVisible();
  await expect(after.getByTestId("review-empty")).toHaveCount(0);

  await after.keyboard.press("3");
  await expect.poll(async () => (await readStore(after, "reviewEvents")).length).toBe(1);
  expect((await readStore(after, "reviewEvents"))[0]?.["rating"]).toBe("good");
  await expect(after.getByTestId("review-empty")).toBeVisible();
  await expect(after.getByTestId("review-card")).toHaveCount(0);
});

// ---------------------------------------------------------------- X6
const KINDS = [
  "dot-product",
  "scale",
  "dot-variance",
  "softmax",
  "attention",
  "matmul",
  "rope",
  "score-matrix-bytes",
  "kv-cache-bytes",
  "weight-params",
];

test("X6: 全ディスプレイ数式に、目的・平易な手順・小さな数の計算例が日本語で併記される", async ({ page }) => {
  await page.goto(M3_PATH);
  const displays = await page.locator(".katex-display").count();
  expect(displays).toBeGreaterThanOrEqual(3);
  await expect(page.locator('[data-testid="math-block"] .katex-display')).toHaveCount(displays);

  const blocks = await page.getByTestId("math-block").evaluateAll((nodes) => {
    const strip = (el: Element | null) => {
      if (!el) return null;
      const c = el.cloneNode(true) as Element;
      c.querySelectorAll(".katex, .katex-display").forEach((n) => n.remove());
      return (c.textContent ?? "").trim();
    };
    const visible = (el: Element | null) => !!el && el.getClientRects().length > 0;
    return nodes.map((b) => {
      const q = (id: string) => b.querySelector(`[data-testid="${id}"]`);
      const ex = q("math-example");
      return {
        id: b.getAttribute("data-math-id"),
        displays: b.querySelectorAll(".katex-display").length,
        purpose: strip(q("math-purpose")),
        steps: Array.from(q("math-steps")?.querySelectorAll("li") ?? []).map((li) => strip(li) ?? ""),
        exampleText: strip(ex),
        kind: ex?.getAttribute("data-example-kind") ?? null,
        inputs: ex?.getAttribute("data-example-inputs") ?? null,
        result: ex?.getAttribute("data-example-result") ?? null,
        values: Array.from(ex?.querySelectorAll('[data-testid="math-example-value"]') ?? []).map((v) => ({
          data: v.getAttribute("data-value"),
          text: v.textContent ?? "",
        })),
        allVisible: [q("math-purpose"), q("math-steps"), ex].every(visible),
      };
    });
  });

  expect(blocks).toHaveLength(displays);
  const ids = blocks.map((b) => b.id);
  expect(new Set(ids).size).toBe(ids.length);
  for (const b of blocks) {
    const at = `数式 ${b.id}`;
    expect(b.displays, at).toBe(1);
    expect(b.allVisible, `${at}: 説明が非表示`).toBe(true);
    expect(b.purpose ?? "", `${at}: 目的`).toMatch(JA);
    expect((b.purpose ?? "").length, `${at}: 目的が短すぎる`).toBeGreaterThanOrEqual(12);
    expect(b.steps.length, `${at}: 手順は 2 つ以上`).toBeGreaterThanOrEqual(2);
    for (const s of b.steps) {
      expect(s, `${at}: 手順は数式だけでなく平易な日本語`).toMatch(JA);
      expect(s.length).toBeGreaterThanOrEqual(8);
    }
    expect(b.exampleText ?? "", `${at}: 計算例`).toMatch(JA);
    expect(KINDS, `${at}: kind`).toContain(b.kind);

    const inputs = JSON.parse(b.inputs ?? "null") as unknown;
    const result = JSON.parse(b.result ?? "null") as unknown;
    expect(inputs).not.toBeNull();
    const expected = flat(result);
    expect(expected.length).toBeGreaterThan(0);
    expect(b.values.length, `${at}: 表示値の数`).toBe(expected.length);
    b.values.forEach((v, i) => {
      const want = expected[i] ?? NaN;
      const got = Number(v.data);
      expect(Math.abs(got - want), `${at} 値 ${i}`).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(want)));
      const token = /-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/i.exec(v.text.replace(/(?<=\d),(?=\d)/g, ""));
      expect(token, `${at}: 表示 "${v.text}" に数値がない`).not.toBeNull();
      expect(Math.abs(Number(token?.[0]) - want)).toBeLessThanOrEqual(Math.max(5e-4 * Math.abs(want), 5e-5));
    });
    const text = [b.purpose, b.exampleText, ...b.steps].join("\n");
    expect(text, `${at}: Em-dash`).not.toMatch(EM_DASH);
  }
});
