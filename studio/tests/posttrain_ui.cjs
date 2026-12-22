const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('@playwright/test');

async function check(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 } });
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  const row = { step: 1, loss: 1, lr: 0, tokens_per_second: 2, vram: 0, margin: 0, accuracy: 0, val_reward: 0 };
  const grpoZeros = { reward_std: 0, zero_advantage_fraction: 0, optimizer_steps: 0 };
  const replies = {
    '/api/env': {}, '/api/runs': ['demo'],
    '/api/runs/demo/metrics': [{ ...row, ...grpoZeros }, { ...row, step: 2, val_reward: null }],
    '/api/checkpoints': [{ run_id: 'merged', which: 'latest', step: 1, config: { context_len: 64 } }],
    '/api/hf/adapters': { available: true, adapters: ['hf'] }, '/api/lora/adapters': ['low'],
  };
  await page.addInitScript(() => {
    window.EventSource = class extends EventTarget {
      constructor() { super(); window.metrics = this; }
      close() {}
    };
  });
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url());
    if (url.host !== 'studio.test') return route.abort();
    if (!url.pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', url.pathname === '/' ? 'index.html' : url.pathname) });
    }
    if (url.pathname.endsWith('/generate/stream')) return route.fulfill({
      contentType: 'text/event-stream',
      body: 'event: token\ndata: {"id":3,"text":"東京","top":[]}\n\nevent: done\ndata: {}\n\n',
    });
    if (url.pathname.startsWith('/api/jobs/')) return route.fulfill({ status: 409, json: { detail: 'GPU busy' } });
    return route.fulfill({ json: replies[url.pathname] ?? {} });
  });
  await page.goto('http://studio.test/');
  page.setDefaultTimeout(4000);
  const fits = async () => assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const alignedColumns = async (selector, count) => {
    const boxes = await page.locator(selector).evaluateAll((items) =>
      items.map((item) => {
        const { x, y, width } = item.getBoundingClientRect();
        return { x, y, width };
      }));
    assert.equal(new Set(boxes.map(({ x }) => x)).size, count);
    assert(Math.max(...boxes.map(({ width }) => width)) - Math.min(...boxes.map(({ width }) => width)) < 1);
    if (boxes.length === count) assert.equal(new Set(boxes.map(({ y }) => y)).size, 1);
  };
  const pick = async (kind) => {
    await page.locator('input[name=kind][value="' + kind + '"]').check();
    await fits();
  };
  const submit = async (url, button = '#job-submit') => {
    const [request] = await Promise.all([page.waitForRequest('http://studio.test/api/' + url), page.click(button)]);
    return request.postDataJSON();
  };
  await page.click('#table-details summary');
  await page.waitForSelector('#chart-margin circle');
  const rows = page.locator('#metric-table tbody tr');
  const cell = (row, label) => row.locator(`td[data-label="${label}"]`);
  const readout = (label) => page.locator('#readouts > div').filter({ has: page.getByText(label, { exact: true }) }).locator('dd');
  assert.equal(await rows.count(), 2);
  assert.equal(await cell(rows.first(), 'Val reward').innerText(), '未計測');
  assert.equal(await cell(rows.last(), 'Val reward').innerText(), '0.000');
  const grpoMetrics = [
    { key: 'reward_std', label: 'Reward std', zero: '0.000', nonzero: '0.125' },
    { key: 'zero_advantage_fraction', label: 'Zero adv', zero: '0.000', nonzero: '0.500' },
    { key: 'optimizer_steps', label: 'Opt steps', zero: '0', nonzero: '1,234' },
  ];
  for (const { key, label, zero } of grpoMetrics) {
    const plot = page.locator(`#chart-${key}`);
    await plot.locator('circle').first().waitFor();
    assert.equal(await plot.locator('../figcaption').innerText(), label);
    assert((await plot.locator('svg').getAttribute('aria-label')).includes(`最新は ${label} ${zero}。`));
    assert.equal(await readout(label).innerText(), `${zero}step 1`);
    assert.equal(await cell(rows.last(), label).innerText(), zero);
    assert.equal(await cell(rows.first(), label).innerText(), '未計測');
  }
  await alignedColumns('#readouts > div', 2);
  assert.equal(await page.isVisible('#chart-kl'), false);
  const replay = async (data) => page.evaluate((data) => {
    window.metrics.dispatchEvent(new MessageEvent('metric', { data: JSON.stringify(data) }));
  }, data);
  await replay({ ...row, ...grpoZeros });
  await replay({
    ...row, step: 2, val_reward: null, margin: 0.75, kl: 0, trainable_params: 1234,
    reward_std: 0.125, zero_advantage_fraction: 0.5, optimizer_steps: 1234,
  });
  await page.waitForSelector('#chart-kl circle');
  assert.equal(await rows.count(), 2);
  assert.match(await rows.first().innerText(), /0\.750/);
  assert.equal(await readout('学習対象パラメータ').innerText(), '1,234');
  for (const { label, nonzero } of grpoMetrics) {
    assert.equal(await readout(label).innerText(), nonzero);
    assert.equal(await cell(rows.first(), label).innerText(), nonzero);
  }
  await pick('sft');
  await page.check('[name=lora]');
  await alignedColumns('#job-form .segmented label', 5);
  await alignedColumns('#lora-fields .field', 3);
  await page.fill('#f-rank', '0');
  await page.click('#job-submit');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'f-rank');
  await page.fill('#f-rank', '2');
  const sft = await submit('jobs/sft');
  assert.deepEqual(sft.lora, { rank: 2, alpha: 16, dropout: 0 });
  assert.deepEqual(await submit('lora/merge', '#merge-form button'), { adapter_run: 'low', run_id: 'sft-merged' });
  await page.uncheck('[name=lora]');
  assert(!('lora' in await submit('jobs/sft')));
  await page.click('#theme-toggle');
  await pick('dpo');
  await page.fill('#f-reference', 'ref');
  const dpo = await submit('jobs/dpo');
  assert.equal(dpo.reference, 'ref');
  assert.equal(dpo.beta, 0.1);
  assert(!('lora' in dpo || 'preset' in dpo || 'rank' in dpo));
  await pick('grpo');
  const grpo = await submit('jobs/grpo');
  assert.equal(grpo.group_size, 4);
  assert.equal(grpo.dataset, 'data/grpo-demo.jsonl');
  assert(!('beta' in grpo));
  await pick('hf-sft');
  const hf = await submit('jobs/hf-sft');
  assert.equal(hf.rank, 2);
  for (const key of ['source', 'source_which', 'reference', 'resume', 'lora', 'group_size']) assert(!(key in hf));
  await pick('pretrain');
  const pre = await submit('jobs/pretrain');
  assert.equal(pre.preset, 'nano');
  for (const key of ['model', 'dataset', 'source', 'reference', 'rank', 'beta']) assert(!(key in pre));
  await page.click('#tab-chat');
  await page.selectOption('#ckpt-select', 'hf/HF');
  assert(!await page.isVisible('.topk'));
  await fits();
  await page.fill('#prompt', '日本の首都は？');
  const gen = await submit('hf/generate/stream', '#gen-send');
  assert.equal(gen.run_id, 'hf');
  assert(!('which' in gen || 'chat' in gen));
  await page.getByText('東京', { exact: true }).first().waitFor();
  for (const width of [768, 1024, 1240, 1440]) {
    await page.setViewportSize({ width, height: 960 });
    await fits();
    assert(!await page.isVisible('.topk'));
    const areas = await page.locator('.chat-layout').evaluate((element) => getComputedStyle(element).gridTemplateAreas);
    assert.equal(areas, width <= 1240 ? '"conversation settings"' : '"settings conversation"');
  }
  await page.selectOption('#ckpt-select', 'merged/latest');
  assert(await page.isVisible('.topk'));
  await fits();
  await page.click('#tab-training');
  await pick('hf-sft');
  await alignedColumns('#job-form .segmented label', 5);
  await alignedColumns('#lora-fields .field', 3);
  await alignedColumns('#readouts > div', 6);
  await page.click('#tab-chat');
  replies['/api/hf/adapters'].available = false;
  await page.reload();
  await page.waitForSelector('.chat-settings .hf-hint');
  assert.match(await page.innerText('.chat-settings .hf-hint'), /--extra hf/);
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch();
  try { await check(browser); } finally { await browser.close(); }
})().catch((err) => { console.error(err); process.exitCode = 1; });
