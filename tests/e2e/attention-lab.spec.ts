import { expect, test, type Page } from "@playwright/test";
import { M3_PATH, readStore } from "./support";

test.use({ viewport: { width: 1440, height: 900 } });

const THETA_BASE = 10_000;
const HEAD_DIM = 128;

function theta(pairIndex: number): number {
  return THETA_BASE ** (-(2 * pairIndex) / HEAD_DIM);
}

async function openLab(page: Page) {
  await page.goto(M3_PATH);
  const lab = page.getByTestId("attention-rope-lab");
  await lab.scrollIntoViewIfNeeded();
  await expect(lab).toBeVisible();
  return lab;
}

async function num(page: Page, testId: string, attribute: string): Promise<number> {
  const value = await page.getByTestId(testId).getAttribute(attribute);
  return Number(value);
}

async function setSlider(page: Page, testId: string, key: string) {
  const slider = page.getByTestId(testId);
  await slider.focus();
  await page.keyboard.press(key);
}

const DEFAULT_SHAPES: Record<string, Record<string, string>> = {
  mha: { q: "1,32,8192,128", k: "1,32,8192,128", v: "1,32,8192,128" },
  mqa: { q: "1,32,8192,128", k: "1,1,8192,128", v: "1,1,8192,128" },
  gqa: { q: "1,32,8192,128", k: "1,8,8192,128", v: "1,8,8192,128" },
};

const KV_BYTES: Record<string, number> = {
  mha: 4_294_967_296,
  mqa: 134_217_728,
  gqa: 1_073_741_824,
  mla: 301_989_888,
};

const WEIGHT_BYTES: Record<string, number> = {
  mha: 4_294_967_296,
  mqa: 2_214_592_512,
  gqa: 2_684_354_560,
  mla: 2_566_914_048,
};

// 2_214_592_512 is exactly 2.0625 GiB, a rounding tie, so accept either side.
const FORMATTED: Record<number, RegExp> = {
  4_294_967_296: /4\.00 GiB/,
  134_217_728: /128\.00 MiB/,
  1_073_741_824: /1\.00 GiB/,
  301_989_888: /288\.00 MiB/,
  2_214_592_512: /2\.0[67] GiB/,
  2_684_354_560: /2\.50 GiB/,
  2_566_914_048: /2\.39 GiB/,
};

test.describe("Attention variants, shape inspector and the KV versus weights balance", () => {
  test("opens on MHA with the documented default shapes", async ({ page }) => {
    await openLab(page);
    await expect(page.getByTestId("variant-mha")).toHaveAttribute("aria-checked", "true");
    const names = await page
      .getByTestId("shape-row")
      .evaluateAll((rows) => rows.map((row) => row.getAttribute("data-name")));
    expect(names).toEqual(["x", "q", "k", "v", "scores", "weights", "context", "output"]);
    const shape = async (name: string) =>
      page.locator(`[data-testid="shape-row"][data-name="${name}"]`).getAttribute("data-shape");
    expect(await shape("x")).toBe("1,8192,4096");
    expect(await shape("scores")).toBe("1,32,8192,8192");
    expect(await shape("output")).toBe("1,8192,4096");
  });

  for (const variant of ["mha", "mqa", "gqa", "mla"]) {
    test(`switching to ${variant} updates shapes and byte bars together`, async ({ page }) => {
      await openLab(page);
      await page.getByTestId(`variant-${variant}`).click();
      await expect(page.getByTestId(`variant-${variant}`)).toHaveAttribute("aria-checked", "true");
      const expectedShapes = DEFAULT_SHAPES[variant];
      if (expectedShapes) {
        for (const [name, shape] of Object.entries(expectedShapes)) {
          await expect(
            page.locator(`[data-testid="shape-row"][data-name="${name}"]`),
          ).toHaveAttribute("data-shape", shape);
        }
      }
      const kv = KV_BYTES[variant] as number;
      const weights = WEIGHT_BYTES[variant] as number;
      await expect(page.getByTestId("kv-bar")).toHaveAttribute("data-bytes", String(kv));
      await expect(page.getByTestId("weights-bar")).toHaveAttribute("data-bytes", String(weights));
      await expect(page.getByTestId("kv-bar")).toContainText(FORMATTED[kv] as RegExp);
      await expect(page.getByTestId("weights-bar")).toContainText(FORMATTED[weights] as RegExp);
    });
  }
});

test.describe("2D and 3D RoPE stay in sync (same requestId, <= 1e-10)", () => {
  test("moving m updates both views from one request", async ({ page }) => {
    await openLab(page);
    await setSlider(page, "rope-m-slider", "End");
    await expect(page.getByTestId("rope-m-slider")).toHaveAttribute("aria-valuenow", "512");
    await expect
      .poll(async () => {
        const two = await page.getByTestId("rope-2d").getAttribute("data-request-id");
        const three = await page.getByTestId("rope-3d").getAttribute("data-request-id");
        const m2 = await page.getByTestId("rope-2d").getAttribute("data-m");
        const m3 = await page.getByTestId("rope-3d").getAttribute("data-m");
        return two !== null && two === three && m2 === "512" && m3 === "512";
      })
      .toBe(true);

    const angle = 512 * theta(0);
    expect(Math.abs((await num(page, "rope-2d", "data-x")) - Math.cos(angle))).toBeLessThanOrEqual(1e-10);
    expect(Math.abs((await num(page, "rope-2d", "data-y")) - Math.sin(angle))).toBeLessThanOrEqual(1e-10);
    expect(Math.abs((await num(page, "rope-3d", "data-x")) - Math.cos(angle))).toBeLessThanOrEqual(1e-10);
    expect(Math.abs((await num(page, "rope-3d", "data-y")) - Math.sin(angle))).toBeLessThanOrEqual(1e-10);
    expect(await num(page, "rope-3d", "data-z")).toBe(512);
  });

  test("the 3D point drops to the 2D point for any pair and position", async ({ page }) => {
    await openLab(page);
    for (const [mKey, iKey] of [
      ["Home", "End"],
      ["ArrowRight", "ArrowRight"],
      ["End", "Home"],
    ] as const) {
      await setSlider(page, "rope-m-slider", mKey);
      await setSlider(page, "rope-i-slider", iKey);
      await expect
        .poll(async () => {
          const a = await page.getByTestId("rope-2d").getAttribute("data-request-id");
          const b = await page.getByTestId("rope-3d").getAttribute("data-request-id");
          return a !== null && a === b;
        })
        .toBe(true);
      const m = Number(await page.getByTestId("rope-m-slider").getAttribute("aria-valuenow"));
      const i = Number(await page.getByTestId("rope-i-slider").getAttribute("aria-valuenow"));
      expect(Number(await page.getByTestId("rope-2d").getAttribute("data-m"))).toBe(m);
      expect(Number(await page.getByTestId("rope-2d").getAttribute("data-pair-index"))).toBe(i);
      const x2 = await num(page, "rope-2d", "data-x");
      const y2 = await num(page, "rope-2d", "data-y");
      const x3 = await num(page, "rope-3d", "data-x");
      const y3 = await num(page, "rope-3d", "data-y");
      expect(Math.abs(x2 - x3)).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(y2 - y3)).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(x3 - Math.cos(m * theta(i)))).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(y3 - Math.sin(m * theta(i)))).toBeLessThanOrEqual(1e-10);
      expect(Math.hypot(x3, y3)).toBeCloseTo(1, 12);
    }
  });

  test("the slider ranges are 0..512 for m and 0..63 for the pair index", async ({ page }) => {
    await openLab(page);
    const m = page.getByTestId("rope-m-slider");
    await expect(m).toHaveAttribute("aria-valuemin", "0");
    await expect(m).toHaveAttribute("aria-valuemax", "512");
    await expect(m).toHaveAttribute("aria-valuenow", "0");
    const i = page.getByTestId("rope-i-slider");
    await expect(i).toHaveAttribute("aria-valuemin", "0");
    await expect(i).toHaveAttribute("aria-valuemax", "63");
  });

  test("draws a distance decay curve", async ({ page }) => {
    await openLab(page);
    await expect(page.getByTestId("rope-decay-curve")).toBeVisible();
  });
});

test.describe("3D camera controls", () => {
  test("rotates with arrow keys and never passes the poles", async ({ page }) => {
    await openLab(page);
    const canvas = page.getByTestId("rope-3d-canvas");
    await canvas.focus();
    const yaw0 = await num(page, "rope-3d", "data-yaw");
    await page.keyboard.press("ArrowRight");
    const yaw1 = await num(page, "rope-3d", "data-yaw");
    expect(yaw1).not.toBe(yaw0);
    await page.keyboard.press("ArrowLeft");
    await page.keyboard.press("ArrowLeft");
    expect(await num(page, "rope-3d", "data-yaw")).toBeLessThan(yaw0);
    for (let i = 0; i < 80; i += 1) {
      await page.keyboard.press("ArrowUp");
    }
    expect(await num(page, "rope-3d", "data-pitch")).toBeLessThanOrEqual(Math.PI / 2 + 1e-9);
    for (let i = 0; i < 160; i += 1) {
      await page.keyboard.press("ArrowDown");
    }
    expect(await num(page, "rope-3d", "data-pitch")).toBeGreaterThanOrEqual(-Math.PI / 2 - 1e-9);
  });

  test("rotates with a mouse drag", async ({ page }) => {
    await openLab(page);
    const canvas = page.getByTestId("rope-3d-canvas");
    const box = await canvas.boundingBox();
    expect(box).not.toBeNull();
    const startX = (box?.x ?? 0) + (box?.width ?? 0) / 2;
    const startY = (box?.y ?? 0) + (box?.height ?? 0) / 2;
    const before = await num(page, "rope-3d", "data-yaw");
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + 60, startY + 10, { steps: 6 });
    await page.mouse.up();
    expect(await num(page, "rope-3d", "data-yaw")).not.toBe(before);
  });

  test("does not rotate by itself under prefers-reduced-motion", async ({ browser }) => {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      reducedMotion: "reduce",
    });
    const page = await context.newPage();
    await openLab(page);
    const yaw = await num(page, "rope-3d", "data-yaw");
    const pitch = await num(page, "rope-3d", "data-pitch");
    await page.waitForTimeout(1500);
    expect(await num(page, "rope-3d", "data-yaw")).toBe(yaw);
    expect(await num(page, "rope-3d", "data-pitch")).toBe(pitch);
    await context.close();
  });
});

test.describe("3D failure paths keep the lesson usable", () => {
  test("falls back when getContext returns null, finishes the mission in 2D, then recovers", async ({ page }) => {
    await page.addInitScript(() => {
      (window as unknown as { __forceCanvasNull: boolean }).__forceCanvasNull = true;
      const original = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, ...args: unknown[]) {
        const flag = (window as unknown as { __forceCanvasNull?: boolean }).__forceCanvasNull;
        if (flag && this.getAttribute("data-testid") === "rope-3d-canvas") {
          return null;
        }
        return (original as (...a: unknown[]) => unknown).apply(this, args);
      } as typeof original;
    });
    await openLab(page);
    const three = page.getByTestId("rope-3d");
    await expect(three).toHaveAttribute("data-state", "fallback");
    await expect(page.getByTestId("rope-3d-fallback")).toBeVisible();
    await expect(page.getByTestId("rope-3d-fallback-reason")).not.toBeEmpty();
    await expect(page.getByTestId("rope-3d-retry")).toBeVisible();

    const mission = page.getByTestId("micro-mission");
    await expect(mission).toHaveAttribute("data-total-steps", "3");
    await expect(mission).toHaveAttribute("data-complete", "false");
    await page.getByTestId("variant-gqa").click();
    await setSlider(page, "rope-m-slider", "End");
    await setSlider(page, "rope-i-slider", "ArrowRight");
    await expect(mission).toHaveAttribute("data-completed-steps", "3");
    await expect(mission).toHaveAttribute("data-complete", "true");
    expect(await num(page, "rope-2d", "data-m")).toBe(512);

    await page.evaluate(() => {
      (window as unknown as { __forceCanvasNull: boolean }).__forceCanvasNull = false;
    });
    await page.getByTestId("rope-3d-retry").click();
    await expect(three).toHaveAttribute("data-state", "ready");
    await expect(page.getByTestId("rope-3d-fallback")).toBeHidden();
  });

  test("falls back when the simulation worker exceeds 3000 ms, keeps 2D alive, and retries", async ({ page }) => {
    await page.addInitScript(() => {
      (window as unknown as { __LLM_LEARNING_TEST__: { simDelayMs: number } }).__LLM_LEARNING_TEST__ = {
        simDelayMs: 4500,
      };
    });
    await openLab(page);
    await setSlider(page, "rope-m-slider", "End");
    const started = Date.now();
    await expect(page.getByTestId("rope-3d")).toHaveAttribute("data-state", "fallback", {
      timeout: 8_000,
    });
    expect(Date.now() - started).toBeGreaterThanOrEqual(2_500);
    await expect(page.getByTestId("rope-3d-fallback-reason")).not.toBeEmpty();
    await expect(page.getByTestId("rope-2d")).toHaveAttribute("data-m", "512");
    const angle = 512 * theta(0);
    expect(Math.abs((await num(page, "rope-2d", "data-x")) - Math.cos(angle))).toBeLessThanOrEqual(1e-10);

    await page.evaluate(() => {
      (window as unknown as { __LLM_LEARNING_TEST__: { simDelayMs: number } }).__LLM_LEARNING_TEST__ = {
        simDelayMs: 0,
      };
    });
    await page.getByTestId("rope-3d-retry").click();
    await expect(page.getByTestId("rope-3d")).toHaveAttribute("data-state", "ready", {
      timeout: 8_000,
    });
  });
});

test.describe("Guided micro-mission", () => {
  test("advances through three steps with the 3D view available", async ({ page }) => {
    await openLab(page);
    const mission = page.getByTestId("micro-mission");
    await expect(mission).toHaveAttribute("data-completed-steps", "0");
    await page.getByTestId("variant-mqa").click();
    await expect(mission).toHaveAttribute("data-completed-steps", "1");
    await setSlider(page, "rope-m-slider", "End");
    await expect(mission).toHaveAttribute("data-completed-steps", "2");
    await setSlider(page, "rope-i-slider", "End");
    await expect(mission).toHaveAttribute("data-completed-steps", "3");
    await expect(mission).toHaveAttribute("data-complete", "true");
  });
});

test.describe("Attention heatmap with arbitrary tokens and mask switching", () => {
  async function cells(page: Page) {
    return page.getByTestId("heatmap-cell").evaluateAll((nodes) =>
      nodes.map((node) => ({
        row: Number(node.getAttribute("data-row")),
        col: Number(node.getAttribute("data-col")),
        weight: Number(node.getAttribute("data-weight")),
      })),
    );
  }

  test("builds an n by n map from the typed tokens", async ({ page }) => {
    await openLab(page);
    await page.getByTestId("heatmap-tokens").fill("the cat sat down");
    await expect.poll(async () => (await cells(page)).length).toBe(16);
  });

  test("rows sum to one, and the causal switch zeroes the future", async ({ page }) => {
    await openLab(page);
    await page.getByTestId("heatmap-tokens").fill("a b c d e");
    const toggle = page.getByTestId("mask-causal-toggle");
    await expect(toggle).toHaveAttribute("role", "switch");
    if ((await toggle.getAttribute("aria-checked")) === "true") {
      await toggle.click();
    }
    await expect(toggle).toHaveAttribute("aria-checked", "false");
    await expect.poll(async () => (await cells(page)).length).toBe(25);
    let open = await cells(page);
    expect(open.some((c) => c.col > c.row && c.weight > 1e-9)).toBe(true);
    for (let r = 0; r < 5; r += 1) {
      const total = open.filter((c) => c.row === r).reduce((s, c) => s + c.weight, 0);
      expect(Math.abs(total - 1)).toBeLessThanOrEqual(1e-6);
    }

    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-checked", "true");
    await expect
      .poll(async () => (await cells(page)).filter((c) => c.col > c.row).every((c) => c.weight <= 1e-12))
      .toBe(true);
    open = await cells(page);
    for (let r = 0; r < 5; r += 1) {
      const total = open.filter((c) => c.row === r).reduce((s, c) => s + c.weight, 0);
      expect(Math.abs(total - 1)).toBeLessThanOrEqual(1e-6);
    }
    expect(open.find((c) => c.row === 0 && c.col === 0)?.weight).toBeCloseTo(1, 6);
  });

  test("handles a single token and rejects nothing silently", async ({ page }) => {
    await openLab(page);
    await page.getByTestId("heatmap-tokens").fill("solo");
    await expect.poll(async () => (await cells(page)).length).toBe(1);
    expect((await cells(page))[0]?.weight).toBeCloseTo(1, 6);
  });
});

test.describe("Prediction gate (AC-G-09, prediction first)", () => {
  test("hides the result until a prediction is submitted, then orders the timestamps", async ({ page }) => {
    await openLab(page);
    const gate = page.getByTestId("prediction-gate");
    await gate.scrollIntoViewIfNeeded();
    await expect(page.getByTestId("experiment-result")).toHaveCount(0);

    const submit = page.getByTestId("prediction-submit");
    if (await submit.isEnabled()) {
      await submit.click();
    }
    await expect(page.getByTestId("experiment-result")).toHaveCount(0);

    await page.getByTestId("prediction-text").fill("マスクを外すと将来の語を参照して損失が不自然に下がる");
    await gate.locator('[data-testid^="prediction-choice-"]').first().check();
    await submit.click();

    const result = page.getByTestId("experiment-result");
    await expect(result).toBeVisible();
    const predicted = Number(await result.getAttribute("data-predicted-at"));
    const revealed = Number(await result.getAttribute("data-revealed-at"));
    expect(Number.isFinite(predicted)).toBe(true);
    expect(predicted).toBeGreaterThan(0);
    expect(predicted).toBeLessThanOrEqual(revealed);

    const logs = await readStore(page, "predictionLogs");
    expect(logs.length).toBe(1);
    expect(logs[0]?.predictedAt).toBe(predicted);
  });
});
