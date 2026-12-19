import { expect, test, type Page } from '@playwright/test';
import { z } from 'zod';
import { decode, encode, trainBpe } from '../../src/numerics/bpe';
import { probabilities } from '../../src/numerics/sampling';
import { DESKTOP, at, closeTo, hydrated, loadFixture, numAttr, press, typeInto } from '../helpers/b-flow';
import { completeMission } from '../helpers/b-flow-ladder';

test.use({ viewport: DESKTOP });

// ---------- M1 ----------

const graphSchema = z.object({ graph: z.array(z.object({ id: z.string(), value: z.number(), grad: z.number() })).min(3) }).passthrough();

test('AC-M1-04: forward and backward values on graph nodes equal the fixture within 1e-9', async ({ page }) => {
  const fixture = graphSchema.parse(loadFixture('m1-autograd')).graph;
  await page.goto('learn/m1-autograd');
  const nodes = page.getByTestId('graph-node');
  await hydrated(nodes.first());
  await expect(nodes).toHaveCount(fixture.length);
  const ids = await nodes.evaluateAll((els) => els.map((e) => e.getAttribute('data-graph-id')));
  expect(ids).toEqual(fixture.map((n) => n.id));
  await expect(nodes.first()).not.toHaveAttribute('data-value', /.+/);

  await page.getByTestId('autograd-forward').click();
  await expect(nodes.first()).toHaveAttribute('data-value', /.+/);
  await expect(nodes.first()).not.toHaveAttribute('data-grad', /.+/);
  for (let i = 0; i < fixture.length; i += 1) {
    expect(closeTo(await numAttr(nodes.nth(i), 'data-value'), at(fixture, i).value, 1e-9), `forward ${at(fixture, i).id}`).toBe(true);
  }
  await page.getByTestId('autograd-backward').click();
  for (let i = 0; i < fixture.length; i += 1) {
    await expect(nodes.nth(i)).toHaveAttribute('data-grad', /.+/);
    expect(closeTo(await numAttr(nodes.nth(i), 'data-grad'), at(fixture, i).grad, 1e-9), `backward ${at(fixture, i).id}`).toBe(true);
  }
});

test('AC-M1-02: reusing a node accumulates gradients (a*a + a)', async ({ page }) => {
  await page.goto('learn/m1-autograd');
  const input = page.getByTestId('reuse-a');
  await hydrated(input);
  for (const a of [2, 3, -0.5, 0, 1.25]) {
    await typeInto(input, String(a));
    await expect.poll(async () => numAttr(page.getByTestId('reuse-value'), 'data-value')).toBeCloseTo(a * a + a, 9);
    await expect.poll(async () => numAttr(page.getByTestId('reuse-grad'), 'data-value')).toBeCloseTo(2 * a + 1, 9);
  }
});

function surface(x: number, y: number): { z: number; gx: number; gy: number } {
  const t = Math.tanh(x * y);
  const s = 1 - t * t;
  return { z: t + 0.25 * x * x, gx: y * s + 0.5 * x, gy: x * s };
}

async function readSurface(page: Page): Promise<{ x: number; y: number; z: number; gx: number; gy: number }> {
  const el = page.getByTestId('surface-3d');
  return {
    x: await numAttr(el, 'data-x'),
    y: await numAttr(el, 'data-y'),
    z: await numAttr(el, 'data-z'),
    gx: await numAttr(el, 'data-grad-x'),
    gy: await numAttr(el, 'data-grad-y'),
  };
}

test('A: the M1 surface and its gradient vector equal the closed form within 1e-9', async ({ page }) => {
  await page.goto('learn/m1-autograd');
  const root = page.getByTestId('surface-3d');
  await hydrated(root);
  await expect(root).toHaveAttribute('data-state', 'ready');
  const sx = page.getByTestId('surface-x-slider');
  const sy = page.getByTestId('surface-y-slider');
  for (const [kx, ky] of [[0, 0], [3, 5], [7, 2]] as const) {
    await press(sx, ['Home', ...Array.from({ length: kx }, () => 'ArrowRight')]);
    await press(sy, ['Home', ...Array.from({ length: ky }, () => 'ArrowRight')]);
    const ax = Number(await sx.getAttribute('aria-valuenow'));
    const ay = Number(await sy.getAttribute('aria-valuenow'));
    await expect.poll(async () => (await readSurface(page)).x).toBeCloseTo(ax, 9);
    await expect.poll(async () => (await readSurface(page)).y).toBeCloseTo(ay, 9);
    const got = await readSurface(page);
    const want = surface(ax, ay);
    expect(Math.abs(got.z - want.z)).toBeLessThanOrEqual(1e-9);
    expect(Math.abs(got.gx - want.gx)).toBeLessThanOrEqual(1e-9);
    expect(Math.abs(got.gy - want.gy)).toBeLessThanOrEqual(1e-9);
  }
});

test('A: keyboard orbit follows orbitCameraByKey and clamps pitch', async ({ page }) => {
  await page.goto('learn/m1-autograd');
  const root = page.getByTestId('surface-3d');
  const canvas = page.getByTestId('surface-3d-canvas');
  await hydrated(canvas);
  await expect(canvas).toHaveAttribute('tabindex', '0');
  const yaw0 = await numAttr(root, 'data-yaw');
  await press(canvas, ['ArrowRight']);
  expect(Math.abs((await numAttr(root, 'data-yaw')) - (yaw0 + Math.PI / 36))).toBeLessThan(1e-9);
  await press(canvas, ['ArrowLeft', 'ArrowLeft']);
  expect(Math.abs((await numAttr(root, 'data-yaw')) - (yaw0 - Math.PI / 36))).toBeLessThan(1e-9);
  await press(canvas, Array.from({ length: 60 }, () => 'ArrowUp'));
  const pitch = await numAttr(root, 'data-pitch');
  expect(pitch).toBeLessThanOrEqual(Math.PI / 2 + 1e-9);
  expect(pitch).toBeGreaterThan(Math.PI / 2 - 1e-6);
});

test('A: no auto rotation under reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('learn/m1-autograd');
  const root = page.getByTestId('surface-3d');
  await hydrated(root);
  const yaw = await root.getAttribute('data-yaw');
  await page.waitForTimeout(1_500);
  expect(await root.getAttribute('data-yaw')).toBe(yaw);
});

test('A: a missing canvas context falls back with a reason, retry recovers, the mission needs no 3D', async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __forceCanvasNull?: boolean }).__forceCanvasNull = true;
  });
  await page.goto('learn/m1-autograd');
  const root = page.getByTestId('surface-3d');
  await hydrated(root);
  await expect(root).toHaveAttribute('data-state', 'fallback');
  await expect(page.getByTestId('surface-3d-fallback')).toBeVisible();
  expect((await page.getByTestId('surface-3d-fallback-reason').innerText()).trim().length).toBeGreaterThan(0);
  await completeMission(page, 'm1-autograd');
  await page.evaluate(() => {
    (window as unknown as { __forceCanvasNull?: boolean }).__forceCanvasNull = false;
  });
  await page.getByTestId('surface-3d-retry').click();
  await expect(root).toHaveAttribute('data-state', 'ready');
});

// ---------- M2 ----------

function byteLength(text: string): number {
  return new TextEncoder().encode(text).length;
}

interface BpeRow {
  left: number;
  right: number;
  id: number;
}

async function readBpe(page: Page): Promise<{ rows: BpeRow[]; tokens: number[]; vocab: number; count: number; bpt: number; decoded: string }> {
  const rows = await page
    .getByTestId('bpe-merge-row')
    .evaluateAll((els) => els.map((e) => [e.getAttribute('data-left'), e.getAttribute('data-right'), e.getAttribute('data-new-id')]));
  const tokens = await page.getByTestId('bpe-token').evaluateAll((els) => els.map((e) => e.getAttribute('data-token-id')));
  return {
    rows: rows.map((r) => ({ left: Number(r[0]), right: Number(r[1]), id: Number(r[2]) })),
    tokens: tokens.map(Number),
    vocab: await numAttr(page.getByTestId('bpe-vocab-size'), 'data-value'),
    count: await numAttr(page.getByTestId('bpe-token-count'), 'data-value'),
    bpt: await numAttr(page.getByTestId('bpe-bytes-per-token'), 'data-value'),
    decoded: await page.getByTestId('bpe-decoded').innerText(),
  };
}

function expectBpe(text: string, merges: [number, number][], got: Awaited<ReturnType<typeof readBpe>>): void {
  expect(got.rows.map((r) => [r.left, r.right])).toEqual(merges);
  expect(got.rows.map((r) => r.id)).toEqual(merges.map((_, i) => 256 + i));
  expect(got.vocab).toBe(256 + merges.length);
  const ids = encode(text, merges);
  expect(got.tokens).toEqual(ids);
  expect(got.count).toBe(ids.length);
  expect(Math.abs(got.bpt - byteLength(text) / ids.length)).toBeLessThan(1e-9);
  expect(got.decoded).toBe(text);
  expect(decode(ids, merges)).toBe(text);
}

test('AC-M2-04: the stepper vocabulary, merges, tokens and bytes per token equal src/numerics/bpe', async ({ page }) => {
  const text = '吾輩は猫である。名前はまだ無い。吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。';
  await page.goto('learn/m2-bpe');
  await typeInto(page.getByTestId('bpe-text'), text);
  await expect(page.getByTestId('bpe-merge-row')).toHaveCount(0);
  const base = await readBpe(page);
  expect(base.vocab).toBe(256);
  expect(base.count).toBe(byteLength(text));
  expect(base.bpt).toBe(1);

  for (let k = 1; k <= 3; k += 1) {
    await page.getByTestId('bpe-step').click();
    await expect(page.getByTestId('bpe-merge-row')).toHaveCount(k);
    expectBpe(text, trainBpe(text, k), await readBpe(page));
  }
  await typeInto(page.getByTestId('bpe-merge-count'), '20');
  await page.getByTestId('bpe-train').click();
  const merges = trainBpe(text, 20);
  await expect(page.getByTestId('bpe-merge-row')).toHaveCount(merges.length);
  expectBpe(text, merges, await readBpe(page));

  await typeInto(page.getByTestId('bpe-text'), `${text}。`);
  await expect(page.getByTestId('bpe-merge-row')).toHaveCount(0);
});

test('AC-M2-02: combining marks, Japanese and emoji round-trip through the lab', async ({ page }) => {
  const text = 'a\u0301b \u65e5\u672c\u8a9e \u{1F600}\u{1F600} a\u0301b \u65e5\u672c\u8a9e \u{1F600}\u{1F600}';
  await page.goto('learn/m2-bpe');
  await typeInto(page.getByTestId('bpe-text'), text);
  await typeInto(page.getByTestId('bpe-merge-count'), '8');
  await page.getByTestId('bpe-train').click();
  const merges = trainBpe(text, 8);
  await expect(page.getByTestId('bpe-merge-row')).toHaveCount(merges.length);
  expectBpe(text, merges, await readBpe(page));
});

test('AC-M2: the lab mission completes with real actions', async ({ page }) => {
  await page.goto('learn/m2-bpe');
  await completeMission(page, 'm2-bpe');
});

// ---------- M4 ----------

async function shapeOf(page: Page, name: string): Promise<string | null> {
  return page.locator(`[data-testid="shape-row"][data-name="${name}"]`).getAttribute('data-shape');
}

test('AC-M4-01: GPT-2 small accounts for 124,439,808 parameters with the exact breakdown', async ({ page }) => {
  await page.goto('learn/m4-transformer-gpt');
  const total = page.getByTestId('param-total');
  await hydrated(total);
  await expect(total).toHaveAttribute('data-params', '124439808');
  const row = (n: string): ReturnType<Page['locator']> => page.locator(`[data-testid="param-row"][data-name="${n}"]`);
  await expect(row('wte')).toHaveAttribute('data-params', '38597376');
  await expect(row('wpe')).toHaveAttribute('data-params', '786432');
  await expect(row('block')).toHaveAttribute('data-params', '7087872');
  await expect(row('block')).toHaveAttribute('data-multiplier', '12');
  await expect(row('ln_f')).toHaveAttribute('data-params', '1536');
  await expect(row('lm_head')).toHaveCount(0);

  await page.getByTestId('gpt-tie-toggle').click();
  await expect(total).toHaveAttribute('data-params', String(124439808 + 50257 * 768));
  await expect(row('lm_head')).toHaveAttribute('data-params', '38597376');
  await page.getByTestId('gpt-tie-toggle').click();

  await typeInto(page.getByTestId('gpt-L'), '6');
  await expect(total).toHaveAttribute('data-params', String(124439808 - 6 * 7087872));
  await expect(row('block')).toHaveAttribute('data-multiplier', '6');
});

test('AC-M4-03: shape rows follow the (B,T,d,h,L,V) formulas and invalid input is an error', async ({ page }) => {
  await page.goto('learn/m4-transformer-gpt');
  await hydrated(page.getByTestId('gpt-B'));
  expect(await shapeOf(page, 'scores')).toBe('1,12,1024,1024');
  expect(await shapeOf(page, 'logits')).toBe('1,1024,50257');
  for (const [id, v] of [['gpt-B', '2'], ['gpt-T', '64'], ['gpt-h', '4'], ['gpt-d', '256'], ['gpt-V', '1000']] as const) {
    await typeInto(page.getByTestId(id), v);
  }
  await expect(page.getByTestId('gpt-error')).toHaveCount(0);
  await expect.poll(() => shapeOf(page, 'q')).toBe('2,4,64,64');
  expect(await shapeOf(page, 'scores')).toBe('2,4,64,64');
  expect(await shapeOf(page, 'mlp_hidden')).toBe('2,64,1024');
  expect(await shapeOf(page, 'logits')).toBe('2,64,1000');

  await typeInto(page.getByTestId('gpt-h'), '7');
  await expect(page.getByTestId('gpt-error')).toBeVisible();
  expect((await page.getByTestId('gpt-error').innerText()).trim().length).toBeGreaterThan(0);
  await expect(page.getByTestId('shape-row')).toHaveCount(0);
  await expect(page.getByTestId('param-total')).toHaveCount(0);
  await typeInto(page.getByTestId('gpt-h'), '8');
  await expect(page.getByTestId('gpt-error')).toHaveCount(0);
  await expect.poll(() => shapeOf(page, 'q')).toBe('2,8,64,32');
});

test('AC-M4: the lab mission completes with real actions', async ({ page }) => {
  await page.goto('learn/m4-transformer-gpt');
  await completeMission(page, 'm4-transformer-gpt');
});

// ---------- M6 ----------

async function readProbs(page: Page): Promise<number[]> {
  const raw = await page.getByTestId('sampling-prob').evaluateAll((els) => els.map((e) => e.getAttribute('data-prob')));
  return raw.map(Number);
}

const LOGITS = [2, 1, 0.5, 0, -1, -2.5];

test('AC-M6-01: displayed distributions equal src/numerics/sampling within 1e-12', async ({ page }) => {
  await page.goto('learn/m6-sampling-kvcache');
  await typeInto(page.getByTestId('sampling-logits'), LOGITS.join(', '));
  const cases: [number, number, number][] = [
    [1, 6, 1],
    [0.7, 3, 1],
    [1, 6, 0.9],
    [0.5, 4, 0.8],
    [0.05, 6, 1],
  ];
  for (const [t, k, p] of cases) {
    await typeInto(page.getByTestId('sampling-temperature'), String(t));
    await typeInto(page.getByTestId('sampling-top-k'), String(k));
    await typeInto(page.getByTestId('sampling-top-p'), String(p));
    const want = probabilities(LOGITS, t, k, p);
    await expect(page.getByTestId('sampling-prob')).toHaveCount(LOGITS.length);
    await expect
      .poll(async () => {
        const got = await readProbs(page);
        return got.length === want.length && got.every((g, i) => Math.abs(g - at(want, i)) <= 1e-12);
      }, { message: `T=${t} k=${k} p=${p}` })
      .toBe(true);
  }
});

test('AC-M6-03/04: counters read t(t+1)/2 against t and the estimate is 2 GiB per sequence', async ({ page }) => {
  await page.goto('learn/m6-sampling-kvcache');
  const mem = page.getByTestId('kv-memory');
  await hydrated(mem);
  await expect(mem).toHaveAttribute('data-bytes', '2147483648');
  await typeInto(page.getByTestId('kv-tokens'), '12');
  await expect(mem).toHaveAttribute('data-bytes', String(2 * 32 * 4096 * 2 * 12));
  for (let t = 1; t <= 5; t += 1) {
    await page.getByTestId('kv-step').click();
    await expect(page.getByTestId('kv-step-index')).toHaveAttribute('data-value', String(t));
    await expect(page.getByTestId('kv-count-nocache')).toHaveAttribute('data-value', String((t * (t + 1)) / 2));
    await expect(page.getByTestId('kv-count-cache')).toHaveAttribute('data-value', String(t));
  }
  await page.getByTestId('kv-run').click();
  await expect(page.getByTestId('kv-count-nocache')).toHaveAttribute('data-value', '78');
  await expect(page.getByTestId('kv-count-cache')).toHaveAttribute('data-value', '12');
  await page.getByTestId('kv-reset').click();
  await expect(page.getByTestId('kv-step-index')).toHaveAttribute('data-value', '0');
  await typeInto(page.getByTestId('kv-layers'), '16');
  await expect(mem).toHaveAttribute('data-bytes', String(2 * 16 * 4096 * 2 * 12));
});

test('L: only the latest request is shown when the simulation answers late', async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __LLM_LEARNING_TEST__?: { simDelayMs: number } }).__LLM_LEARNING_TEST__ = { simDelayMs: 600 };
  });
  await page.goto('learn/m6-sampling-kvcache');
  await typeInto(page.getByTestId('sampling-logits'), LOGITS.join(', '));
  await typeInto(page.getByTestId('sampling-top-k'), '6');
  await typeInto(page.getByTestId('sampling-top-p'), '1');
  await typeInto(page.getByTestId('sampling-temperature'), '0.5');
  await typeInto(page.getByTestId('sampling-temperature'), '1.5');
  const want = probabilities(LOGITS, 1.5, 6, 1);
  await expect
    .poll(async () => {
      const got = await readProbs(page);
      return got.length === want.length && got.every((g, i) => Math.abs(g - at(want, i)) <= 1e-12);
    }, { timeout: 10_000 })
    .toBe(true);
  await page.waitForTimeout(1_000);
  const settled = await readProbs(page);
  expect(settled.every((g, i) => Math.abs(g - at(want, i)) <= 1e-12)).toBe(true);
});

test('AC-M6: the lab mission completes with real actions', async ({ page }) => {
  await page.goto('learn/m6-sampling-kvcache');
  await completeMission(page, 'm6-sampling-kvcache');
});
