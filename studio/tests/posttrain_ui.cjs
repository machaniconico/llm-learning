const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium, expect } = require('@playwright/test');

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
  for (const control of [page.locator('#chat-refresh'), page.locator('label').filter({ has: page.locator('#compare-mode') })]) {
    const box = await control.boundingBox();
    assert(box.width >= 44 && box.height >= 44);
  }
  const presets = page.locator('#generation-presets');
  const history = page.locator('#chat-history');
  const historyLabel = page.locator('label').filter({ has: history });
  const count = page.locator('#history-count');
  await expect(history).toBeDisabled();
  assert((await historyLabel.boundingBox()).height >= 44);
  const presetBox = await presets.boundingBox();
  assert((await page.locator('#sliders').boundingBox()).y - (presetBox.y + presetBox.height) >= 16);
  await expect(history).toHaveCSS('opacity', '1');
  await expect(history).toHaveCSS('border-top-style', 'solid');
  await expect(count).toHaveCSS('font-size', '14px');
  const initialTheme = await page.locator('html').getAttribute('data-theme');
  for (const theme of [initialTheme, initialTheme === 'dark' ? 'light' : 'dark']) {
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    const contrasts = await historyLabel.evaluate((label) => {
      const luminance = (color) => color.match(/\d+/g).map((value) => {
        const channel = Number(value) / 255;
        return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
      }).reduce((sum, channel, index) => sum + channel * [0.2126, 0.7152, 0.0722][index], 0);
      const background = luminance(getComputedStyle(label.closest('.chat-settings')).backgroundColor);
      const checkbox = getComputedStyle(label.querySelector('input'));
      return [getComputedStyle(label).color, getComputedStyle(document.querySelector('#history-count')).color,
        checkbox.borderTopColor]
        .map((color) => {
          const foreground = luminance(color);
          return (Math.max(foreground, background) + 0.05) / (Math.min(foreground, background) + 0.05);
        });
    });
    assert(contrasts.every((ratio) => ratio >= 4.5), `${theme} history contrast: ${contrasts}`);
    await page.click('#theme-toggle');
  }
  await expect(presets.locator('[aria-pressed=true]')).toHaveText('バランス');
  for (const [label, values] of [
    ['正確', ['0.20', '20', '0.85', '1.05']],
    ['創造的', ['1.20', '100', '0.98', '1.10']],
    ['バランス', ['0.80', '40', '0.95', '1.00']],
  ]) {
    const button = presets.getByRole('button', { name: label });
    await button.click();
    await expect(presets.locator('[aria-pressed=true]')).toHaveText(label);
    assert((await button.boundingBox()).height >= 44);
    for (const [i, key] of ['temperature', 'top_k', 'top_p', 'repetition_penalty'].entries()) {
      assert.equal(Number(await page.inputValue('#s-' + key)), Number(values[i]));
      await expect(page.locator('output[for="s-' + key + '"]')).toHaveText(values[i]);
    }
    await page.press('#s-temperature', 'ArrowRight');
    await expect(presets.locator('[aria-pressed=true]')).toHaveCount(0);
    await page.press('#s-temperature', 'ArrowLeft');
    await fits();
  }
  const ask = async (prompt, endpoint = 'generate/stream') => {
    await page.fill('#prompt', prompt);
    const body = await submit(endpoint, '#gen-send');
    await expect(page.locator('#gen-send')).toBeEnabled();
    return body;
  };
  await page.check('#chat-mode input[value=chat]');
  const log = page.locator('#log');
  await expect(log).toContainText('前の会話は引き継がれません。');
  await history.check();
  await expect(log).toContainText('前の会話を引き継いで質問できます。');
  await history.uncheck();
  await expect(log).toContainText('前の会話は引き継がれません。');
  await history.check();
  await page.check('#compare-mode');
  await expect(history).toBeChecked();
  await expect(history).toBeDisabled();
  await expect(log).toContainText('前の会話は引き継がれません。');
  await page.uncheck('#compare-mode');
  await expect(log).toContainText('前の会話を引き継いで質問できます。');
  const question = { role: 'user', content: '首都は？' };
  assert.deepEqual((await ask(question.content)).messages, [question]);
  await expect(count).toHaveText('履歴 1 往復');
  for (const body of [
    'event: done\ndata: {}\n\n',
    'event: token\ndata: {"id":3,"text":"未完","top":[]}\n\n',
  ]) {
    await page.route('**/generate/stream', (route) =>
      route.fulfill({ contentType: 'text/event-stream', body }), { times: 1 });
    await ask('空応答または切断');
    await expect(count).toHaveText('履歴 1 往復');
  }
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  await page.route('**/generate/stream', async (route) => {
    await pending;
    await route.abort();
  }, { times: 1 });
  await page.fill('#prompt', '中断');
  await submit('generate/stream', '#gen-send');
  await expect(history).toBeDisabled();
  await page.click('#gen-stop');
  release();
  await expect(history).toBeEnabled();
  await expect(count).toHaveText('履歴 1 往復');
  const followUp = await ask('どこ？');
  assert.equal(followUp.prompt, 'どこ？');
  assert.deepEqual(followUp.messages, [question, { role: 'assistant', content: '東京' },
    { role: 'user', content: 'どこ？' }]);
  await expect(count).toHaveText('履歴 2 往復');
  await fits();
  await page.click('#chat-clear');
  await expect(count).toHaveText('履歴 0 往復');
  assert.deepEqual((await ask(question.content)).messages, [question]);
  await page.check('#compare-mode');
  await expect(history).toBeDisabled();
  await expect(count).toHaveText('履歴 0 往復');
  await page.uncheck('#compare-mode');
  await history.check();
  await ask('再開');
  await history.uncheck();
  await expect(count).toHaveText('履歴 0 往復');
  await history.check();
  await ask('切替前');
  await page.selectOption('#ckpt-select', 'hf/HF');
  await expect(count).toHaveText('履歴 0 往復');
  await history.check();
  assert.deepEqual((await ask(question.content, 'hf/generate/stream')).messages, [question]);
  await expect(count).toHaveText('履歴 1 往復');
  await history.uncheck();
  await page.selectOption('#ckpt-select', 'merged/latest');
  await page.check('#chat-mode input[value=complete]');
  await expect(history).toBeDisabled();
  assert(!('messages' in await ask('続き')));
  await page.click('#chat-clear');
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
  // Keep both streams under test control so B cannot start while A holds the GPU.
  const requests = [];
  const blocked = [];
  await page.route('**/generate/stream', async (route) => {
    const request = route.request();
    requests.push(request.postDataJSON());
    await new Promise((release) => blocked.push(release));
    const text = request.url().includes('/hf/') ? 'after' : 'before';
    const token = JSON.stringify({ text, id: 1, top: [] });
    await route.fulfill({ contentType: 'text/event-stream',
      body: `event: token\ndata: ${token}\n\nevent: done\ndata: {}\n\n` });
  });
  await page.check('#compare-mode');
  await page.selectOption('#compare-ckpt', 'hf/HF');
  await page.fill('#prompt', '比較');
  const waitForStream = () => page.waitForRequest('**/generate/stream');
  const startComparison = async () => {
    await Promise.all([waitForStream(), page.click('#gen-send')]);
    await page.waitForSelector('.comparison [data-busy]');
  };
  const finishFirst = async () => {
    const next = waitForStream();
    blocked.shift()();
    await next;
    await page.waitForSelector('.comparison section:nth-child(2)[data-busy]');
  };
  await startComparison();
  await expect(presets.locator('button:disabled')).toHaveCount(3);
  assert(!('messages' in requests[0]));
  assert.equal(requests.length, 1);
  await finishFirst();
  const { run_id, which, chat, ...settings } = requests[0];
  assert.equal(run_id, 'merged');
  assert.equal(which, 'latest');
  assert.equal(chat, false);
  assert.equal(settings.prompt, '比較');
  assert.deepEqual(requests[1], { ...settings, run_id: 'hf' });
  blocked.shift()();
  await page.waitForSelector('#gen-send:enabled');
  assert.deepEqual(await page.locator('.comparison .turn-text').allTextContents(), ['before', 'after']);
  for (const meta of await page.locator('.comparison .turn-meta').allTextContents()) {
    assert.match(meta, /1 tokens .*tok\/s/);
  }
  await alignedColumns('.comparison section', 2);
  await page.setViewportSize({ width: 375, height: 812 });
  await fits();
  for (const stopSecond of [false, true]) {
    await startComparison();
    if (stopSecond) await finishFirst();
    await page.click('#gen-stop');
    await page.waitForSelector('#gen-send:enabled');
    blocked.shift()();
    assert.match(await page.innerText('#gen-meta'), /中断/);
  }
  assert.equal(requests.length, 5);
  await page.uncheck('#compare-mode');
  assert(!await page.isVisible('#compare-ckpt'));
  assert(await page.isVisible('.topk'));

  const matrix = (p) => [[1, 0], [p, 1 - p]];
  replies['/api/inspect/attention'] = {
    tokens: ['a', 'b'], n_layers: 2, n_heads: 2,
    weights: [[matrix(0.25), matrix(0.5)], [matrix(0.75), matrix(1)]],
  };
  await page.click('#tab-inspector');
  await page.fill('#attn-text', 'ab');
  assert.deepEqual(await submit('inspect/attention', '#attn-run'),
    { run_id: 'merged', which: 'latest', text: 'ab', max_tokens: 32 });
  const cells = page.locator('#attn-map svg rect');
  await cells.first().waitFor();
  assert.equal(await cells.count(), 4);
  await cells.nth(2).hover();
  assert.match(await page.textContent('#attn-value'), /b → a: 0.250/);
  await page.selectOption('#attn-layer', '1');
  await page.selectOption('#attn-head', '1');
  await cells.first().focus();
  await page.keyboard.press('ArrowDown');
  assert.match(await page.textContent('#attn-value'), /b → a: 1.000/);
  const checkpoint = replies['/api/checkpoints'][0];
  replies['/api/checkpoints'].push({ ...checkpoint, run_id: 'another' });
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await page.waitForSelector('#attn-ckpt option[value="another/latest"]', { state: 'attached' });
  assert.equal(await cells.count(), 4);
  assert.equal(await page.inputValue('#attn-layer'), '1');
  assert.equal(await page.inputValue('#attn-head'), '1');
  assert.match(await page.textContent('#attn-value'), /b → a: 1.000/);
  await fits();

  checkpoint.step = 2;
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await page.locator('#attn-ckpt option[value="merged/latest"]').filter({ hasText: '(step 2)' })
    .waitFor({ state: 'attached' });
  assert.equal(await cells.count(), 0);
  assert.equal(await page.inputValue('#attn-ckpt'), 'merged/latest');

  replies['/api/tokenizer/inspect'] = { tokens: ['ab'], ids: [262], bytes: [97, 98], characters: 2, compression: 2 };
  replies['/api/tokenizer/merges'] = { steps: [
    { step: 0, pair: null, merged: '', tokens: ['a', 'b'], count: 2 },
    { step: 1, pair: ['a', 'b'], merged: 'ab', tokens: ['ab'], count: 1 },
  ] };
  await page.click('#tab-tokenizer');
  await page.fill('#tok-text', 'ab');
  await page.click('#bpe-next');
  assert.equal(await page.innerText('#bpe-tokens mark'), 'ab');
  assert.equal(await page.innerText('#bpe-stats'), '2 バイト → 1 トークン（50.0% 削減）');
  await page.click('#bpe-prev');
  assert.equal(await page.inputValue('#bpe-step'), '0');
  await page.press('#bpe-step', 'End');
  assert.equal(await page.inputValue('#bpe-step'), '1');
  await page.click('#bpe-play');
  assert.equal(await page.innerText('#bpe-play'), '一時停止');
  await page.click('#bpe-play');
  assert.equal(await page.innerText('#bpe-play'), '自動再生');
  await page.click('#bpe-play');
  await page.waitForSelector('#bpe-next:disabled');
  await fits();
  await page.click('#tab-chat');
  replies['/api/hf/adapters'].available = false;
  await page.reload();
  await page.waitForSelector('.chat-settings .hf-hint');
  assert.match(await page.innerText('.chat-settings .hf-hint'), /--extra hf/);
  await checkGlossary(page);
  assert.deepEqual(errors, []);
}

async function checkGlossary(page) {
  const dialog = page.getByRole('dialog', { name: '用語検索' });
  const query = page.locator('#glossary-query');
  const count = page.locator('#glossary-count');
  const cards = dialog.locator('.glossary-card:visible');
  const focus = () => page.evaluate(() => document.activeElement.id);
  const fits = async () => assert(await dialog.evaluate((element) => {
    const results = element.querySelector('.glossary-results');
    return document.documentElement.scrollWidth <= innerWidth &&
      element.scrollWidth <= element.clientWidth && results.scrollWidth <= results.clientWidth;
  }));

  await page.click('#glossary-open');
  assert(await dialog.isVisible());
  assert.equal(await focus(), 'glossary-query');
  const all = await cards.count();
  assert(all >= 35 && all <= 40);
  assert.equal(await count.innerText(), `${all} 件`);
  await fits();

  for (const keyword of ['GQA', 'Grouped Query Attention', '　ｇＱＡ　 attention  ']) {
    await query.fill(keyword);
    assert.equal(await count.innerText(), '1 件');
    assert.match(await cards.first().innerText(), /GQA/);
  }
  await query.fill('選好');
  assert(await cards.getByRole('heading', { name: '直接選好最適化' }).isVisible());
  await query.fill('存在しない語');
  assert.equal(await count.innerText(), '0 件');
  assert.equal(await cards.count(), 0);
  assert(await dialog.getByText(/条件に一致する用語が見つかりませんでした/).isVisible());
  await fits();

  await page.locator('#glossary-close').focus();
  await page.keyboard.press('Shift+Tab');
  assert.equal(await focus(), 'glossary-clear');
  await page.keyboard.press('Tab');
  assert.equal(await focus(), 'glossary-close');
  await page.click('#glossary-close');
  assert.equal(await dialog.isVisible(), false);
  assert.equal(await focus(), 'glossary-open');

  await page.fill('#prompt', '途中の入力');
  await page.keyboard.press('Control+k');
  assert(await dialog.isVisible());
  assert.equal(await focus(), 'glossary-query');
  await page.keyboard.press('Escape');
  assert.equal(await dialog.isVisible(), false);
  assert.equal(await focus(), 'prompt');
  assert.equal(await page.inputValue('#prompt'), '途中の入力');
  await page.keyboard.press('/');
  assert.equal(await dialog.isVisible(), false);

  await page.locator('#tab-chat').focus();
  await page.keyboard.press('/');
  assert.equal(await focus(), 'glossary-query');
  await page.mouse.click(2, 2);
  assert.equal(await dialog.isVisible(), false);
  assert.equal(await focus(), 'tab-chat');

  await page.click('#theme-toggle');
  await page.keyboard.press('Meta+k');
  assert(await dialog.isVisible());
  await page.click('#glossary-clear');
  assert.equal(await query.inputValue(), '');
  assert.equal(await cards.count(), all);
  await page.selectOption('#glossary-category', 'posttrain');
  const filtered = await cards.count();
  assert(filtered > 0 && filtered < all);
  assert((await cards.locator('.badge').allTextContents()).every((label) => label === '事後学習'));
  await query.fill('GQA');
  assert.equal(await count.innerText(), '0 件');
  await page.selectOption('#glossary-category', 'inspector');
  await fits();
  await cards.getByRole('button', { name: 'Model Inspector を開く' }).click();
  assert.equal(await dialog.isVisible(), false);
  assert.equal(await focus(), 'tab-inspector');
  assert(await page.isVisible('#panel-inspector'));
  assert.equal(new URL(page.url()).hash, '#inspector');
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
}

async function checkGuide(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 } });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });
  const workspace = {
    corpus: { ready: false, docs: 0, bytes: 0 },
    tokenizer: { ready: false, vocab_size: null, train_tokens: 0, val_tokens: 0 },
    demos: { sft: false, dpo: false, grpo: false },
    checkpoints_count: 0, lora_count: 0, hf_count: 0,
  };
  const checkpoints = [];
  const requests = [];
  const replies = {
    '/api/workspace/status': workspace, '/api/checkpoints': checkpoints,
    '/api/runs': [], '/api/lora/adapters': [], '/api/hf/adapters': { available: false, adapters: [] },
  };
  await page.route('**/*', (route) => {
    const request = route.request();
    const { host, pathname } = new URL(request.url());
    if (host !== 'studio.test') return route.fulfill({ contentType: 'text/css', body: '' });
    if (!pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname) });
    }
    if (pathname.startsWith('/api/jobs/')) {
      if (request.method() === 'POST') {
        const body = request.postDataJSON();
        requests.push([pathname, body]);
        return route.fulfill({ json: { job_id: String(requests.length), status: 'running', run_id: body.run_id } });
      }
      const [url, body] = requests[Number(pathname.split('/').at(-1)) - 1];
      if (body.name === 'wiki-ja') workspace.corpus = { ready: true, docs: 123, bytes: 123456 };
      if (url.endsWith('/tokenizer')) workspace.tokenizer = {
        ready: true, vocab_size: body.vocab_size, train_tokens: 5000, val_tokens: 1000,
      };
      if (url.endsWith('/pretrain')) {
        checkpoints.push({ run_id: body.run_id, which: 'latest', step: 200, config: { context_len: 512 } });
        checkpoints.push({ run_id: 'pretrain-2', which: 'latest', step: 200, config: { context_len: 512 } });
        workspace.checkpoints_count = checkpoints.length;
      }
      return route.fulfill({ json: { status: 'completed' } });
    }
    return route.fulfill({ json: replies[pathname] ?? {} });
  });
  await page.goto('http://studio.test/');
  assert(await page.isVisible('#panel-training'));
  await page.click('#tab-guide');
  assert.equal(new URL(page.url()).hash, '#guide');
  const steps = page.locator('#guide-steps button');
  const fits = async () => assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const progress = async (index) => {
    await steps.nth(index).getByText('次のステップ').waitFor();
    assert.equal(await steps.count(), 5);
    assert.deepEqual(await steps.locator('small').allTextContents(),
      Array.from({ length: 5 }, (_, i) => i < index ? '完了' : i === index ? '次のステップ' : '未着手'));
    await steps.nth(index).click();
    await fits();
  };
  await progress(0);
  await page.selectOption('#guide-dataset', 'wiki-ja');
  await page.fill('#guide-docs', '123');
  await page.click('#guide-data button');
  await progress(1);
  assert.deepEqual(requests[0], ['/api/jobs/data', { name: 'wiki-ja', max_docs: 123 }]);
  await page.fill('#guide-vocab', '261');
  assert(await page.locator('#guide-vocab').evaluate((input) => input.validity.rangeUnderflow));
  await page.fill('#guide-vocab', '262');
  assert(await page.locator('#guide-vocab').evaluate((input) => input.validity.valid));
  await page.fill('#guide-vocab', '4096');
  await page.click('#guide-tokenizer button');
  await progress(2);
  assert.deepEqual(requests[1], ['/api/jobs/tokenizer', { vocab_size: 4096 }]);
  await page.fill('#guide-run', 'first');
  await page.fill('#guide-max', '200');
  await page.click('#guide-pretrain button');
  await progress(3);
  assert.deepEqual(requests[2], ['/api/jobs/pretrain', {
    run_id: 'first', preset: 'nano', max_steps: 200, batch_size: 4, compile: false,
  }]);
  await page.click('#theme-toggle');
  for (const method of ['sft', 'lora', 'dpo', 'grpo']) {
    await page.click(`[data-method="${method}"]`);
    await page.waitForSelector('#panel-training');
    const kind = method === 'lora' ? 'sft' : method;
    assert.deepEqual(requests.at(-1), ['/api/jobs/data', { name: `${kind}-demo` }]);
    assert.equal(await page.inputValue('input[name=kind]:checked'), kind);
    assert.equal(await page.isChecked('[name=lora]'), method === 'lora');
    assert.equal(await page.inputValue('#f-source'), 'first');
    assert.equal(await page.inputValue('#f-dataset'), `data/${kind}-demo.jsonl`);
    assert.equal(await page.inputValue('#f-run_id'), method);
    await Promise.all([page.waitForResponse('**/api/checkpoints'), page.click('#tab-guide')]);
  }
  await page.selectOption('#guide-source', 'pretrain-2/latest');
  await page.click('[data-method="sft"]');
  await page.waitForSelector('#panel-training');
  assert.equal(await page.inputValue('#f-source'), 'pretrain-2');
  await page.check('[name=lora]');
  assert.equal(await page.inputValue('#f-source'), 'pretrain-2');
  await page.uncheck('[name=lora]');
  assert.equal(await page.inputValue('#f-source'), 'pretrain-2');
  await page.click('#tab-guide');
  workspace.lora_count = 1;
  await page.click('#guide-refresh');
  await progress(4);
  await page.click('[data-open=compare]');
  assert(await page.isChecked('#compare-mode'));
  await page.goto('http://studio.test/#guide');
  await page.reload();
  await page.waitForSelector('#guide-5:not([hidden])');
  await fits();
  await page.setViewportSize({ width: 1280, height: 900 });
  await steps.first().click();
  await fits();
  assert.deepEqual(errors, []);
  await page.close();
  await checkGuidePresets(browser);
}

async function checkGuideRegressions(browser) {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const workspace = {
    corpus: { ready: true, docs: 1, bytes: 100 }, tokenizer: { ready: false },
    demos: { sft: false, dpo: false, grpo: false }, checkpoints_count: 1, lora_count: 1, hf_count: 1,
  };
  const exports = [];
  const inspected = [];
  let tokenizerStarts = 0;
  let statusChecks = 0;
  let labReadyForCompletion = false;
  const replies = {
    '/api/workspace/status': workspace, '/api/runs': ['base'], '/api/lora/adapters': [],
    '/api/checkpoints': [{ run_id: 'base', which: 'latest', step: 12, config: { context_len: 512 } }],
    '/api/hf/adapters': { available: false, adapters: ['ja-nano'] }, '/api/exports': exports,
    '/api/tokenizer/merges': { steps: [] }, '/api/runs/base/metrics': [],
  };
  await page.route('**/*', (route) => {
    const request = route.request();
    const { host, pathname } = new URL(request.url());
    if (host !== 'studio.test') return route.abort();
    if (!pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname) });
    }
    if (pathname === '/api/jobs/tokenizer') {
      tokenizerStarts++;
      return route.fulfill({ json: { status: 'running', job_id: 'guide-tokenizer' } });
    }
    if (pathname === '/api/jobs/guide-tokenizer') {
      statusChecks++;
      if (statusChecks <= 3 || statusChecks === 5) {
        return route.fulfill({ status: 503, json: { detail: 'Job status unavailable' } });
      }
      if (statusChecks === 4 || (tokenizerStarts === 2 && !labReadyForCompletion)) {
        return route.fulfill({ json: { status: 'running' } });
      }
      workspace.tokenizer = { ready: true, vocab_size: 8192, train_tokens: 5000, val_tokens: 1000 };
      return route.fulfill({ json: { status: 'completed' } });
    }
    if (pathname === '/api/tokenizer/inspect') {
      inspected.push(request.postDataJSON().text);
      return workspace.tokenizer.ready
        ? route.fulfill({ json: { tokens: ['ab'], ids: [262], bytes: [97, 98], characters: 2, compression: 2 } })
        : route.fulfill({ status: 404, json: { detail: 'tokenizer.json' } });
    }
    if (pathname.endsWith('/generate/stream')) return route.fulfill({
      contentType: 'text/event-stream',
      body: 'event: token\ndata: {"id":3,"text":"東京","top":[]}\n\nevent: done\ndata: {}\n\n',
    });
    if (pathname.endsWith('/stream')) return route.fulfill({ contentType: 'text/event-stream', body: '' });
    return route.fulfill({ json: replies[pathname] ?? {} });
  });

  await page.goto('http://studio.test/#guide');
  const jaCourse = page.locator('[data-guide-course="ja-nano"]');
  const enCourse = page.locator('[data-guide-course="en-nano"]');
  const dictionary = page.locator('#guide-steps [data-step="2"]');
  const observation = page.locator('#guide-steps [data-step="5"]');
  const openLab = page.locator('#guide-5 [data-open=tokenizer]');
  const text = page.locator('#tok-text');
  const labMessage = page.locator('#tok-message');
  const guideMessage = page.locator('#guide-message');
  await jaCourse.click();
  await expect(page.locator('#guide-run')).toHaveValue('ja-nano-2');
  await expect(page.locator('#ckpt-select option[value="ja-nano/HF"]')).toHaveCount(0);

  await observation.click();
  await openLab.click();
  await expect(labMessage.getByRole('button', { name: '再試行' })).toBeVisible();
  const [edited] = await Promise.all([
    page.waitForResponse('**/api/tokenizer/inspect'), text.fill('ab'),
  ]);
  assert.equal(edited.status(), 404);
  await page.click('#tab-guide');
  await dictionary.click();
  const trainDictionary = page.locator('#guide-tokenizer button.btn-primary');
  const [unavailable] = await Promise.all([
    page.waitForResponse('**/api/jobs/guide-tokenizer'), trainDictionary.click(),
  ]);
  assert.equal(unavailable.status(), 503);
  await expect(enCourse).toBeDisabled();
  await expect(guideMessage).toContainText('ジョブの状態を確認できません');
  assert.equal(statusChecks, 3);
  await expect(enCourse).toBeDisabled();
  await expect(trainDictionary).toBeDisabled();
  await page.click('#guide-refresh');
  await expect(enCourse).toBeDisabled();
  await expect(dictionary.locator('small')).toHaveText('完了');
  await expect(enCourse).toBeEnabled();
  assert.equal(statusChecks, 6);
  assert.equal(tokenizerStarts, 1);

  await observation.click();
  await openLab.click();
  await expect(page.locator('#tok-result')).toBeVisible();
  await expect(labMessage).toBeEmpty();
  await expect(text).toHaveValue('ab');
  assert.deepEqual(inspected, ['日本の首都は東京です。', 'ab', 'ab']);
  await text.fill('');
  await expect(labMessage).toContainText('テキストが空です');
  await page.click('#tab-guide');
  await page.click('#tab-tokenizer');
  await expect(text).toHaveValue('');
  await expect(labMessage).toContainText('テキストが空です');

  // Keep the lab open with a failed inspection until the second job completes.
  await page.click('#tab-guide');
  await dictionary.click();
  workspace.tokenizer.ready = false;
  await Promise.all([page.waitForResponse('**/api/jobs/tokenizer'), trainDictionary.click()]);
  await page.click('#tab-tokenizer');
  await text.fill('ab');
  await expect(labMessage.getByRole('button', { name: '再試行' })).toBeVisible();
  const beforeCompletion = inspected.length;
  labReadyForCompletion = true;
  await expect(page.locator('#tok-result')).toBeVisible();
  await expect(labMessage).toBeEmpty();
  await expect(text).toHaveValue('ab');
  assert.deepEqual(inspected.slice(beforeCompletion), ['ab']);

  await page.click('#tab-chat');
  await page.fill('#prompt', 'こんにちは');
  await page.click('#gen-send');
  await expect.poll(() => page.evaluate(() => localStorage.getItem('slm-observed'))).toBe('base/latest');
  const stepStatus = observation.locator('small');
  await page.click('#tab-guide');
  await page.reload();
  await expect(stepStatus).toHaveText('次のステップ');
  exports.push({ export_name: 'base-int8', run_id: 'base', which: 'latest', step: 12,
    path: 'exports/base-int8', format: 'checkpoint', precision: 'int8', artifact_bytes: 1024 });
  await page.click('#guide-refresh');
  await expect(stepStatus).toHaveText('完了');
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkGuidePresets(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 }, reducedMotion: 'reduce' });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const workspace = {
    corpus: { ready: false, docs: 0, bytes: 0 },
    tokenizer: { ready: false, vocab_size: null, train_tokens: 0, val_tokens: 0 },
    demos: { sft: false, dpo: false, grpo: false },
    checkpoints_count: 0, lora_count: 0, hf_count: 0,
  };
  const model = { run_id: 'ja-nano-3', which: 'latest', step: 300, config: { context_len: 512 } };
  const replies = {
    '/api/env': { device: ' CUDA:0 ', vram: 8 * 1024 ** 3 },
    '/api/workspace/status': workspace,
    '/api/runs': ['ja-nano'], '/api/checkpoints': [],
    '/api/lora/adapters': ['ja-nano-2'], '/api/hf/adapters': { available: false, adapters: [] },
    '/api/kit/status': { ready: false, datasets: {} }, '/api/exports': [],
  };
  const posts = [];
  const held = new Map();
  const failures = new Set();
  let trainingError = '';
  const hold = (url) => {
    let release;
    held.set(url, new Promise((resolve) => { release = resolve; }));
    return () => {
      held.delete(url);
      release();
    };
  };
  await page.route('**/*', async (route) => {
    const request = route.request();
    const { host, pathname } = new URL(request.url());
    if (host !== 'studio.test') return route.fulfill({ contentType: 'text/css', body: '' });
    if (!pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname) });
    }
    if (request.method() === 'POST') posts.push([pathname, request.postDataJSON()]);
    await held.get(pathname);
    if (failures.has(pathname)) return route.fulfill({ status: 400, json: { detail: 'run exists' } });
    if (pathname === '/api/jobs/data') {
      workspace.corpus = { ready: true, docs: request.postDataJSON().max_docs, bytes: 3000 };
      return route.fulfill({ json: { status: 'completed' } });
    }
    if (pathname === '/api/jobs/tokenizer') {
      workspace.tokenizer = { ready: true, vocab_size: request.postDataJSON().vocab_size, train_tokens: 5000, val_tokens: 1500 };
      return route.fulfill({ json: { status: 'completed' } });
    }
    if (pathname === '/api/jobs/pretrain') {
      return route.fulfill({ json: { status: 'running', job_id: 'guide-train', run_id: request.postDataJSON().run_id } });
    }
    if (pathname === '/api/jobs/guide-train') {
      return route.fulfill({ json: { status: trainingError ? 'failed' : 'completed', error: trainingError } });
    }
    if (pathname.endsWith('/stream')) return route.fulfill({ contentType: 'text/event-stream', body: '' });
    if (pathname.endsWith('/metrics')) return route.fulfill({ json: [] });
    if (pathname === '/api/tokenizer/inspect' || pathname === '/api/tokenizer/merges') {
      return route.fulfill({ status: 404, json: { detail: 'tokenizer.json' } });
    }
    return route.fulfill({ json: replies[pathname] ?? {} });
  });

  const course = (id) => page.locator(`[data-guide-course="${id}"]`);
  const steps = page.locator('#guide-steps button');
  const status = page.locator('#guide-course-status[role=status]');
  const lock = page.locator('#guide-course-lock');
  const estimate = page.locator('#guide-course-estimate');
  const message = page.locator('#guide-message');
  const refresh = page.locator('#guide-refresh');
  const run = page.locator('#guide-run');
  const area = page.locator('#tok-text');
  const fields = () => page.locator('#guide-dataset, #guide-docs, #guide-vocab, #guide-preset, #guide-max, #guide-batch')
    .evaluateAll((inputs) => [...inputs.map((input) => input.value), document.querySelector('#guide-run').value]);
  const currentCourse = () => page.evaluate(() => localStorage.getItem('slm-guide-course'));
  const assertBlocked = async (reason, id) => {
    const before = await fields();
    await expect(lock).toContainText(reason);
    await expect(course(id)).toBeDisabled();
    await course(id).evaluate((button) => button.dispatchEvent(new MouseEvent('click', { bubbles: true })));
    assert.deepEqual(await fields(), before);
    assert.equal(await currentCourse(), 'ja-nano');
  };
  const initialEnv = hold('/api/env');
  const initialRuns = hold('/api/runs');
  await page.goto('http://studio.test/#guide');
  await expect(course('ja-nano')).toBeDisabled();
  await expect(lock).toContainText('一覧を確認中');
  assert.equal(await currentCourse(), null);
  initialRuns();
  await expect(course('ja-nano')).toBeEnabled();
  await expect(steps).toHaveText([
    /01.*コーパス準備/, /02.*辞書/, /03.*事前学習/, /04.*初心者キット事後学習/, /05.*量子化書き出し＆FP32 比較/,
  ]);
  const presets = [
    ['ja-nano', '日本語お試し', ['wiki-ja', '2000', '8192', 'nano', '300', '4', 'ja-nano-3']],
    ['ja-small', '日本語しっかり', ['wiki-ja', '8000', '12000', 'small', '600', '4', 'ja-small']],
    ['en-nano', '英語 TinyStories お試し', ['tinystories-en', '5000', '4096', 'nano', '300', '4', 'en-nano']],
  ];
  for (const [id, label, values] of presets) {
    await steps.nth(4).click();
    await course(id).click();
    assert.deepEqual(await fields(), values);
    await expect(steps.first()).toHaveAttribute('aria-current', 'step');
    await expect(status).toContainText(`${label}を適用しました。Run ID は ${values.at(-1)}`);
    await expect(status).toHaveCSS('font-weight', '500');
    await expect(status.getByText(values.at(-1), { exact: true })).toHaveCSS('white-space', 'nowrap');
    await expect(estimate.getByText(`${values[4]} step`, { exact: true }).first()).toHaveCSS('white-space', 'nowrap');
    await expect(course(id)).toHaveAttribute('aria-pressed', 'true');
    await expect(estimate).toContainText('実行環境未確認 / 所要時間 未取得 / 搭載容量は未取得');
    assert.equal(await currentCourse(), id);
  }
  assert.deepEqual(posts, []);
  initialEnv();
  await expect(estimate).toContainText(/CUDA.*数分〜数十分.*VRAM 8.00 GiB/);
  await expect(estimate.getByText('8.00 GiB', { exact: true })).toHaveCSS('white-space', 'nowrap');
  await page.click('#tab-tokenizer');
  await expect(area).toHaveValue('Once upon a time');
  await area.fill('A manual draft');
  await page.click('#tab-guide');
  await course('ja-nano').click();
  await page.click('#tab-tokenizer');
  await expect(area).toHaveValue('A manual draft');
  await area.press('Escape');
  await page.click('#tab-guide');
  await steps.nth(4).click();
  await page.click('#guide-5 [data-open=tokenizer]');
  await expect(area).toHaveValue('');
  await page.click('#tab-guide');

  failures.add('/api/env');
  await page.reload();
  await expect(status).toContainText('前回のコース　日本語お試し');
  await expect(estimate).toContainText('実行環境未確認');
  await expect(course('ja-nano')).toBeEnabled();
  assert.deepEqual(await fields(), ['tinystories-en', '5000', '8192', 'nano', '300', '4', 'pretrain']);
  await course('ja-nano').click();
  await page.fill('#guide-docs', '2500');
  await steps.nth(2).click();
  await run.fill('manual-ja');
  await page.fill('#guide-max', '321');
  const manual = await fields();
  replies['/api/env'] = { device: ' MPS ' };
  failures.delete('/api/env');
  await page.getByRole('button', { name: 'GPU 情報を再取得' }).click();
  await expect(estimate).toContainText(/MPS.*数十分以上.*共有メモリ/);
  await expect(estimate).toContainText('2,000 件 / 語彙 8,192 / nano / 300 step / batch 4');
  await page.click('#tab-training');
  await page.click('#tab-guide');
  await refresh.click();
  await expect(course('ja-nano')).toBeEnabled();
  assert.deepEqual(await fields(), manual);
  await steps.nth(4).click();
  await page.click('#guide-5 [data-open=tokenizer]');
  await expect(area).toHaveValue('日本の首都は東京です。');
  await page.click('#tab-guide');

  replies['/api/env'] = { device: 'cpu' };
  await page.reload();
  await expect(estimate).toContainText(/CPU.*数十分〜数時間以上.*RAM/);
  await course('ja-small').click();
  await expect(estimate).toContainText('small / 600 step は長い側');
  await expect(estimate).toContainText(/学習用メモリの概算 [\d.]+ (MiB|GiB).*活性化/);
  await course('ja-nano').click();

  const endData = hold('/api/jobs/data');
  await page.click('#guide-data button');
  await assertBlocked('ガイドの処理', 'ja-small');
  endData();
  await expect(course('ja-nano')).toBeEnabled();
  assert.deepEqual(posts.at(-1), ['/api/jobs/data', { name: 'wiki-ja', max_docs: 2000 }]);
  await steps.nth(1).click();
  await page.click('#guide-tokenizer button.btn-primary');
  await expect(course('ja-nano')).toBeEnabled();
  assert.deepEqual(posts.at(-1), ['/api/jobs/tokenizer', { vocab_size: 8192 }]);

  await steps.nth(3).click();
  const endKit = hold('/api/kit/prepare');
  await page.click('#kit-prepare');
  await assertBlocked('初心者キットの準備', 'ja-small');
  endKit();
  await expect(course('ja-nano')).toBeEnabled();

  for (const url of ['/api/runs', '/api/checkpoints', '/api/lora/adapters', '/api/hf/adapters']) {
    failures.add(url);
    await refresh.click();
    await assertBlocked('一覧を取得できません', 'ja-small');
    failures.delete(url);
    await refresh.click();
    await expect(course('ja-nano')).toBeEnabled();
  }

  await steps.nth(2).click();
  const submit = page.locator('#guide-pretrain button');
  const pretrainPosts = () => posts.filter(([url]) => url === '/api/jobs/pretrain');
  const beforeCheck = await fields();
  replies['/api/checkpoints'] = [model];
  await submit.click();
  await expect(message).toContainText(/ja-nano-3 は使用済み.*ja-nano-3-2/);
  assert.deepEqual(await fields(), beforeCheck);
  assert.deepEqual(pretrainPosts(), []);
  replies['/api/checkpoints'] = [];
  failures.add('/api/runs');
  await submit.click();
  await expect(message).toContainText('一覧を取得できません');
  assert.deepEqual(await fields(), beforeCheck);
  assert.deepEqual(pretrainPosts(), []);
  failures.delete('/api/runs');
  trainingError = 'run exists, use --resume or another run_id';
  await submit.click();
  await expect(page.locator('#guide-progress')).toContainText(/失敗.*run exists/);
  await expect(submit).toBeEnabled();
  await expect(course('ja-nano')).toBeEnabled();
  assert.equal(pretrainPosts().length, 1);
  assert.deepEqual(await fields(), beforeCheck);
  trainingError = '';
  const endTraining = hold('/api/jobs/guide-train');
  await submit.click();
  await assertBlocked('学習が終わるまで', 'ja-small');
  assert.deepEqual(pretrainPosts(), Array(2).fill(['/api/jobs/pretrain', {
    run_id: 'ja-nano-3', preset: 'nano', max_steps: 300, batch_size: 4, compile: false,
  }]));
  endTraining();
  await expect(course('ja-nano')).toBeEnabled();

  // 遷移時にスクロールを一度だけ行い、遅延した一覧の取得でフォーカスが移動しないことを確認。
  await page.evaluate(() => {
    const scroll = Element.prototype.scrollIntoView;
    window.exportScroll = [];
    Element.prototype.scrollIntoView = function (options) {
      if (this.id === 'export-form' || this.id === 'export-panel') window.exportScroll.push([this.id, options.behavior]);
      return scroll.call(this, options);
    };
  });
  const jump = page.locator('#guide-5 [data-open=export]');
  const exportJump = async (target, focused) => {
    await expect(page.locator('#guide-5')).toContainText(/CPU FP32 比較は INT8 \/ HF.*GGUF.*llama\.cpp/);
    await jump.click();
    await expect(page.locator('#tab-inspector')).toHaveAttribute('aria-selected', 'true');
    await expect(page.locator(focused)).toBeFocused();
    assert.deepEqual(await page.evaluate(() => window.exportScroll.splice(0)), [[target, 'instant']]);
  };
  await steps.nth(4).click();
  await expect(page.locator('#export-source')).toContainText('チェックポイントがありません');
  await exportJump('export-panel', '#export-refresh');
  replies['/api/checkpoints'] = [model];
  await page.click('#tab-guide');
  await expect(course('ja-nano')).toBeEnabled();
  await exportJump('export-form', '#export-ckpt');
  failures.add('/api/checkpoints');
  await page.click('#tab-guide');
  await expect(lock).toContainText('一覧を取得できません');
  await exportJump('export-panel', '#export-refresh');
  failures.delete('/api/checkpoints');
  const endCheckpoints = hold('/api/checkpoints');
  await page.click('#tab-guide');
  await expect(lock).toContainText('一覧を確認中');
  await exportJump('export-panel', '#export-refresh');
  replies['/api/checkpoints'] = [{ ...model, run_id: 'ready-after-load' }];
  endCheckpoints();
  await expect(page.locator('#export-ckpt')).toHaveValue('ready-after-load/latest');
  await expect(page.locator('#export-refresh')).toBeFocused();
  await page.click('#tab-guide');
  await expect(course('ja-nano')).toBeEnabled();

  const layout = async (theme, width) => {
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    const buttons = page.locator('#guide-course-buttons button');
    const boxes = await Promise.all((await buttons.all()).map((button) => button.boundingBox()));
    assert(boxes.every((box) => box.width >= 44 && box.height >= 44 && box.x + box.width <= width));
    assert.equal(await buttons.last().evaluate((button) => getComputedStyle(button).whiteSpace), 'normal');
    if (width === 375) assert(boxes.every((box, i) => !i || box.y >= boxes[i - 1].y + boxes[i - 1].height));
    await expect(jump).toBeVisible();
    const box = await jump.boundingBox();
    assert(box.width >= 44 && box.height >= 44 && box.x + box.width <= width);
    await page.locator('#tab-guide').focus();
    await page.keyboard.press('Tab');
    await expect(buttons.first()).toBeFocused();
    assert(await buttons.first().evaluate((button) => button.matches(':focus-visible') && getComputedStyle(button).outlineStyle !== 'none'));
    await page.keyboard.press('Enter');
    await expect(status).toContainText('日本語お試しを適用しました');
    await page.keyboard.press('Tab');
    await expect(buttons.nth(1)).toBeFocused();
    await page.keyboard.press('Space');
    await expect(status).toContainText('日本語しっかりを適用しました');
    await steps.nth(4).click();
  };
  for (const width of [375, 1280]) {
    await page.setViewportSize({ width, height: 812 });
    await layout('dark', width);
    await page.click('#theme-toggle');
    await layout('light', width);
    await page.click('#theme-toggle');
  }

  replies['/api/env'] = { device: '__proto__' };
  await page.reload();
  await expect(status).toContainText('前回のコース　日本語しっかり');
  await expect(estimate).toContainText('実行環境未確認');
  await page.goto('http://studio.test/#tokenizer');
  await expect(area).toHaveValue('日本の首都は東京です。');
  await page.evaluate(() => localStorage.setItem('slm-guide-course', 'constructor'));
  await page.click('#tab-guide');
  await page.reload();
  await expect(status).toBeEmpty();
  await expect(estimate).toBeHidden();
  await expect(page.locator('#guide-course-buttons [aria-pressed=true]')).toHaveCount(0);
  await page.addInitScript(() => {
    for (const method of ['getItem', 'setItem', 'removeItem']) {
      Storage.prototype[method] = () => { throw new DOMException('Storage disabled', 'SecurityError'); };
    }
  });
  await page.reload();
  await course('ja-small').click();
  assert.deepEqual(await fields(), presets[1][2]);
  await expect(status).toContainText('日本語しっかりを適用しました');
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkKit(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 }, reducedMotion: 'reduce' });
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  const models = [];
  const adapters = [];
  const generations = [];
  let ready = false;
  let attempts = 0;
  let reads = 0;
  let finishPrepare;
  const report = () => ({
    ready, datasets: Object.fromEntries(['sft', 'dpo', 'grpo'].map((kind) => {
      const size = kind === 'sft' ? 36 : 24;
      const samples = [1, 2].map((n) => ({
        messages: [{ content: '<img src=x>' }, { content: '回答' + n }],
        prompt: '問題' + n, answer: '2', chosen: 'はい', rejected: 'いいえ',
      }));
      return [kind, { state: ready ? 'ready' : 'missing', count: ready ? size : 0,
        expected_count: size, path: `data/${kind}-kit.jsonl`, samples: ready ? samples : [] }];
    })),
  });
  await page.route('**/*', (route) => {
    const request = route.request();
    const { host, pathname } = new URL(request.url());
    if (host !== 'studio.test') return route.abort();
    if (!pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname) });
    }
    if (pathname === '/api/kit/status') reads++;
    if (pathname === '/api/kit/prepare') {
      attempts++;
      if (attempts === 1) return route.abort();
      if (attempts < 4) return route.fulfill({ status: 409, json: { detail: attempts === 2 ? 'GPU busy' : 'invalid kit' } });
      ready = true;
      if (attempts === 4) return new Promise((resolve) => {
        finishPrepare = () => resolve(route.fulfill({ json: report() }));
      });
      return route.fulfill({ json: report() });
    }
    if (pathname.startsWith('/api/jobs/')) return route.fulfill({ status: 409, json: { detail: 'GPU busy' } });
    if (pathname === '/api/generate/stream') {
      generations.push(request.postDataJSON());
      return route.fulfill({ contentType: 'text/event-stream',
        body: 'event: token\ndata: {"id":3,"text":"応答","top":[]}\n\nevent: done\ndata: {}\n\n' });
    }
    const replies = {
      '/api/kit/status': report(), '/api/checkpoints': models, '/api/runs': [],
      '/api/hf/adapters': { available: true, adapters: ['hf'] }, '/api/lora/adapters': adapters,
      '/api/workspace/status': { corpus: { ready: false }, tokenizer: { ready: false },
        checkpoints_count: models.length, hf_count: 1, lora_count: adapters.length },
    };
    return route.fulfill({ json: replies[pathname] ?? {} });
  });
  await page.goto('http://studio.test/#guide');
  await page.click('#guide-steps [data-step="4"]');
  await page.locator('#kit-data').getByText(/未作成/).first().waitFor();
  assert.equal(await page.locator('#kit-questions button:disabled').count(), 5);
  assert(await page.isDisabled('[data-course=sft]'));
  const prior = reads;
  for (const text of ['API に接続', 'GPU は使用中', 'uv run llm kit prepare --force']) {
    await page.click('#kit-prepare');
    await page.locator('#kit-error').getByText(text, { exact: false }).first().waitFor();
  }
  assert.equal(reads, prior + 3);
  await Promise.all([page.waitForRequest('**/api/kit/prepare'), page.click('#kit-prepare')]);
  assert(await page.isDisabled('#kit-prepare'));
  assert.equal(await page.getAttribute('#kit-data', 'aria-busy'), 'true');
  await page.evaluate(() => document.querySelector('#kit-prepare').click());
  finishPrepare();
  const preview = page.locator('#kit-preview-sft summary');
  await preview.press('Enter');
  assert.equal(await page.locator('#kit-preview-sft p:visible').count(), 2);
  assert.equal(await page.locator('#kit-data img').count(), 0);
  assert((await preview.evaluate((el) => getComputedStyle(el).outlineStyle)) !== 'none');
  for (let theme = 0; theme < 2; theme++) {
    for (const [width, height] of [[375, 812], [812, 375], [1280, 900]]) {
      await page.setViewportSize({ width, height });
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      assert(await page.locator('#kit button:visible, #kit summary').evaluateAll((els) => els.every((el) =>
        el.offsetHeight >= 44 && el.offsetWidth >= 44)));
    }
    await page.click('#theme-toggle');
  }
  const model = (run_id, which, mtime_ms, posttrained = true) =>
    ({ run_id, which, mtime_ms, posttrained, step: 1, config: { context_len: 512 } });
  models.push(model('other', 'latest', 100, false), model('pretrain', 'best', 1, false));
  adapters.push('kit-lora');
  ready = false;
  await page.click('#guide-refresh');
  await page.locator('#kit-source-sft').getByText(/pretrain\/best/).waitFor();
  await page.locator('#kit-data').getByText(/未作成/).first().waitFor();
  assert(await page.isDisabled('[data-course=dpo]'));
  assert(await page.isDisabled('[data-course=grpo]'));
  assert.equal(await page.locator('#kit-questions button:disabled').count(), 5);
  await page.click('#kit-merge');
  assert.equal(await page.inputValue('#adapter-run'), 'kit-lora');
  assert.equal(await page.inputValue('#merge-id'), 'kit-sft');
  await page.click('#tab-guide');
  for (const [method, run, source, which] of [
    ['lora', 'kit-lora-2', 'pretrain', 'best'], ['sft', 'kit-sft-2', 'pretrain', 'best'],
    ['dpo', 'kit-dpo', 'kit-sft-2', 'latest'], ['grpo', 'kit-grpo', 'kit-dpo', 'best'],
  ]) {
    const kind = method === 'lora' ? 'sft' : method;
    await page.locator('#kit-source-' + kind).filter({ hasText: source + '/' + which }).waitFor();
    await page.locator('[data-course=' + method + ']').press('Enter');
    await page.waitForSelector('#f-source:focus');
    assert.equal(await page.inputValue('#f-dataset'), `data/${kind}-kit.jsonl`);
    if (method === 'lora') {
      await page.uncheck('[name=lora]');
      await page.check('[name=lora]');
    }
    const [request] = await Promise.all([page.waitForRequest('**/api/jobs/' + kind), page.click('#job-submit')]);
    const body = request.postDataJSON();
    assert.equal(body.dataset, `data/${kind}-kit.jsonl`);
    assert.equal(body.run_id, run);
    assert.equal(body.source, source);
    assert.equal(body.source_which, which);
    assert.equal(body.batch_size, kind === 'grpo' ? 1 : 2);
    assert.equal(body.max_steps, kind === 'grpo' ? 30 : 50);
    assert.equal(body.lr, kind === 'sft' ? 5e-5 : 5e-6);
    if (kind !== 'sft') {
      assert.equal(body.reference, source);
      assert.equal(body.reference_which, which);
    }
    if (method === 'lora') {
      assert.deepEqual(body.lora, { rank: 8, alpha: 16, dropout: 0 });
      assert.equal(attempts, 5);
      models.push(model('kit-sft', 'latest', 2));
    }
    if (method === 'sft') models.push(model(run, 'best', 200), model(run, 'latest', 3));
    if (method === 'dpo') {
      assert.equal(body.beta, 0.1);
      models.push(model(run, 'best', 4));
    }
    if (method === 'grpo') {
      assert.equal(body.max_new_tokens, 12);
      assert.equal(body.group_size, 4);
      models.push(model(run, 'latest', 5), model('other-sft', 'latest', 500));
    }
    await Promise.all([page.waitForResponse('**/api/checkpoints'), page.click('#tab-guide')]);
  }
  await page.locator('#kit-pair').filter({ hasText: 'kit-grpo/latest' }).waitFor();
  const chip = page.locator('#kit-questions button').last();
  const question = await chip.innerText();
  await chip.press('Enter');
  await page.waitForSelector('#prompt:focus');
  assert(await page.isChecked('#compare-mode'));
  assert(await page.isChecked('[name=mode][value=chat]'));
  assert.equal(await page.inputValue('#prompt'), question);
  await page.click('#gen-send');
  await page.locator('.comparison .turn-text').nth(1).filter({ hasText: '応答' }).waitFor();
  assert.deepEqual(generations.map((b) => [b.run_id, b.which, b.prompt, b.chat]),
    [['pretrain', 'best', question, true], ['kit-grpo', 'latest', question, true]]);
  models.splice(0, models.length, model('old', 'latest', 1, false), model('new', 'best', 2, false), model('custom', 'best', 3));
  await page.click('#tab-guide');
  await page.locator('#kit-pair').filter({ hasText: 'new/best → custom/best' }).waitFor();

  models.splice(0, models.length, model('pretrain', 'latest', 1, false), model('ja', 'latest', 2, false), model('custom', 'best', 3));
  await page.click('#guide-refresh');
  await page.locator('#kit-pair').filter({ hasText: 'pretrain/latest → custom/best' }).waitFor();
  await page.locator('#kit-status').getByText('3 種類の教材を準備済みです。').waitFor();
  await page.selectOption('#guide-source', 'ja/latest');
  assert.match(await page.textContent('#kit-source-sft'), /ja\/latest/);
  assert.match(await page.textContent('#kit-pair'), /^ja\/latest → custom\/best/);

  let finishStatus;
  const pendingStatus = new Promise((resolve) => { finishStatus = resolve; });
  await page.route('**/api/kit/status', async (route) => {
    await pendingStatus;
    await route.fulfill({ json: report() });
  }, { times: 1 });
  const preparesBeforeFocus = attempts;
  await Promise.all([
    page.waitForRequest('**/api/kit/status'),
    page.evaluate(() => window.dispatchEvent(new Event('focus'))),
  ]);
  try {
    await page.click('[data-course=sft]');
    await page.waitForSelector('#f-source:focus');
    assert.equal(await page.inputValue('#f-source'), 'ja');
    assert.equal(await page.inputValue('#f-source_which'), 'latest');
    assert.equal(attempts, preparesBeforeFocus);
  } finally {
    finishStatus();
  }
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkExport(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 } });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const checkpoints = [];
  const history = [];
  const requests = [];
  let mode = 'busy';
  let finishBenchmark;
  let measuring = new Promise((resolve) => { finishBenchmark = resolve; });
  const comparisons = [];
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  await page.route('**/*', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.host !== 'studio.test') return route.abort();
    if (!url.pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', url.pathname === '/' ? 'index.html' : url.pathname) });
    }
    if (url.pathname === '/api/exports' && mode === 'failure') return route.fulfill({ status: 500, json: {} });
    if (url.pathname === '/api/export/benchmark') {
      const body = request.postDataJSON();
      comparisons.push(body);
      if (mode === 'busy') return route.fulfill({ status: 409, json: { detail: 'GPU busy' } });
      const status = await measuring;
      if (status >= 400) return route.fulfill({ status, json: { detail: 'benchmark failed' } });
      const row = { load_ms: 12, generate_ms: 32, tokens_per_second: 125, generated_tokens: 4,
        text: '<img src=x>' + 'x'.repeat(500), token_ids: [42, 13, 57, 2] };
      return route.fulfill({ json: { ...body, format: 'checkpoint', precision: 'int8',
        source: { run_id: 'base', which: 'best', step: 12 }, fp32: row,
        exported: { ...row, token_ids: [42, 2], generated_tokens: 2, tokens_per_second: null },
        comparison: { exact_match: false, token_match_rate: 0.25, first_diff_index: 1, size_ratio: 0.27, cosine_similarity: 0.99998 } } });
    }
    if (url.pathname === '/api/export') {
      const body = request.postDataJSON();
      requests.push(body);
      if (mode === 'offline') return route.abort();
      if (mode === 'busy' || mode === 'duplicate') {
        return route.fulfill({ status: 409, json: { detail: mode === 'busy' ? 'GPU busy' : 'export already exists: custom' } });
      }
      await pending;
      const item = { ...body, path: 'exports/' + body.export_name, step: 12, source_weight_bytes: 4096,
        export_weight_bytes: 1104, artifact_bytes: 8192, cosine_similarity: 0.99998, max_abs_diff: 0.000123 };
      history.push(item);
      return route.fulfill({ status: 201, json: item });
    }
    const replies = { '/api/checkpoints': checkpoints, '/api/exports': history, '/api/runs': [],
      '/api/lora/adapters': [], '/api/hf/adapters': { available: true, adapters: ['adapter'] } };
    return route.fulfill({ json: replies[url.pathname] ?? {} });
  });
  const fits = async () => assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const choices = () => page.locator('#export-precision option').evaluateAll((options) => options.map((o) => o.value));
  const name = page.locator('#f-export_name');
  const submit = page.locator('#export-submit');
  await page.goto('http://studio.test/#inspector');
  await page.locator('#export-source .empty').waitFor();
  await page.locator('#export-history .empty').waitFor();
  assert(await page.isDisabled('#benchmark-submit'));
  await fits();
  mode = 'failure';
  checkpoints.push({ run_id: 'x'.repeat(80), which: 'latest', step: 10 }, { run_id: 'base', which: 'best', step: 12 });
  await page.click('#export-refresh');
  await page.locator('#export-history .notice-error').waitFor();
  await submit.waitFor();
  assert.equal(await page.locator('#export-ckpt option').count(), 2);
  assert.equal((await name.inputValue()).length, 80);
  await fits();
  await page.selectOption('#export-ckpt', 'base/best');
  assert.equal(await name.inputValue(), 'base-best-gguf-f16');
  assert.deepEqual(await choices(), ['f16', 'f32', 'q8_0']);
  await page.selectOption('#export-format', 'hf');
  assert.deepEqual(await choices(), ['f16', 'f32', 'bf16']);
  assert.equal(await page.inputValue('#export-precision'), 'f16');
  await name.fill('custom');
  await page.selectOption('#export-format', 'checkpoint');
  assert.deepEqual(await choices(), ['int8']);
  assert.equal(await name.inputValue(), 'custom');
  await name.fill('../bad');
  await name.press('Enter');
  assert.equal(await name.getAttribute('aria-invalid'), 'true');
  assert.equal(requests.length, 0);
  await name.fill('custom');
  mode = 'duplicate';
  await submit.click();
  await page.waitForSelector('#f-export_name[aria-invalid=true]');
  assert.equal(await name.getAttribute('aria-describedby'), 'e-export_name');
  assert(await name.evaluate((el) => document.activeElement === el));
  assert.match(await page.textContent('#e-export_name'), /別の名前/);
  mode = 'busy';
  await submit.click();
  await page.locator('#export-error').getByText(/GPU は使用中/).waitFor();
  mode = 'offline';
  await submit.click();
  await page.locator('#export-error').getByText(/通信に失敗/).waitFor();
  assert.equal(await name.inputValue(), 'custom');
  mode = 'success';
  await name.fill('a'.repeat(80));
  await submit.click();
  await page.waitForSelector('#export-form[aria-busy=true]');
  assert(await name.isDisabled() && await submit.isDisabled());
  assert.match(await page.textContent('#export-status'), /書き出し中/);
  release();
  await page.waitForSelector('#export-history .export-row');
  assert.deepEqual(requests.at(-1), { run_id: 'base', which: 'best', format: 'checkpoint', precision: 'int8', export_name: 'a'.repeat(80) });
  const result = await page.textContent('#export-result');
  for (const text of ['73.0%', '4.0 KiB', '1.1 KiB', '8.0 KiB', '0.99998000', '1.2300e-4', 'exports/']) assert(result.includes(text));
  assert.equal(await page.getAttribute('#export-form', 'aria-busy'), 'false');
  assert(await submit.isEnabled());
  await fits();
  await page.click('#theme-toggle');
  await fits();
  const compare = page.locator('#benchmark-submit');
  const target = page.locator('#benchmark-name');
  const prompt = page.locator('#f-bench-prompt');
  const limit = page.locator('#f-bench-limit');
  const output = page.locator('#benchmark-result');
  history.unshift({ ...history[0], export_name: 'other', format: 'hf', precision: 'bf16' },
    { ...history[0], export_name: 'gg', format: 'gguf', precision: 'f16' });
  await page.click('#export-refresh');
  await page.locator('#benchmark-name option[value=gg]:disabled').waitFor({ state: 'attached' });
  assert.match(await target.textContent(), /llama.cpp/);
  assert.equal(await target.inputValue(), 'a'.repeat(80));
  assert.match(await page.textContent('#benchmark-hint'), /INT8.*FP32/);
  assert.equal(await limit.inputValue(), '32');
  await prompt.fill('　');
  await compare.click();
  assert.equal(await prompt.getAttribute('aria-invalid'), 'true');
  assert(await prompt.evaluate((el) => el === document.activeElement));
  await prompt.fill(' Hello ');
  await limit.fill('129');
  await compare.click();
  assert.equal(await limit.getAttribute('aria-invalid'), 'true');
  assert.equal(comparisons.length, 0);
  await limit.fill('4');
  await page.check('#benchmark-chat');
  mode = 'busy';
  await compare.click();
  await page.locator('#benchmark-error[role=alert]').getByText(/GPU は使用中/).waitFor();
  assert.equal(await prompt.inputValue(), ' Hello ');
  mode = 'success';
  await compare.click();
  await page.waitForSelector('#benchmark-form[aria-busy=true]');
  assert(await compare.isDisabled() && await prompt.isDisabled());
  assert.match(await page.textContent('#benchmark-status'), /比較中/);
  await page.locator('#benchmark-form').evaluate((form) => form.requestSubmit());
  finishBenchmark(200);
  await output.locator('summary').first().waitFor();
  assert.equal(comparisons.length, 2);
  assert.deepEqual(comparisons.at(-1), { export_name: 'a'.repeat(80), prompt: ' Hello ', chat: true, max_tokens: 4 });
  assert.equal(await page.getAttribute('#benchmark-form', 'aria-busy'), 'false');
  assert(await compare.isEnabled());
  assert.equal(await output.locator('img').count(), 0);
  for (const text of ['25.0%', '差分は 1', '27.0%', '0.99998000', '125.00 tokens/s', '未計測', '<img src=x>']) {
    assert((await output.textContent()).includes(text), text);
  }
  const generated = output.locator('.benchmark-pair section .benchmark-text');
  await expect(generated.locator('strong')).toHaveText(['生成テキスト', '生成テキスト']);
  await expect(generated.locator('p')).toHaveText(Array(2).fill('<img src=x>' + 'x'.repeat(500)));
  const summary = output.locator('summary').first();
  await summary.focus();
  await summary.press('Enter');
  assert(await output.getByText('42, 13, 57, 2').isVisible());
  for (const control of [compare, target, prompt, limit, summary, page.locator('#benchmark-form .check')]) {
    const box = await control.boundingBox();
    assert(box.width >= 44 && box.height >= 44);
  }
  await fits();
  await page.click('#theme-toggle');
  await fits();
  await page.setViewportSize({ width: 1280, height: 900 });
  await fits();
  // Refresh the list while the old target's comparison is still in flight.
  for (const status of [200, 500]) {
    const selected = await target.inputValue();
    const index = history.findIndex((item) => item.export_name === selected);
    assert(index >= 0);
    measuring = new Promise((resolve) => { finishBenchmark = resolve; });
    const sent = page.waitForRequest('**/api/export/benchmark');
    await compare.click();
    assert.equal((await sent).postDataJSON().export_name, selected);
    const [removed] = history.splice(index, 1);
    await page.click('#export-refresh');
    await page.locator(`#benchmark-name option[value="${selected}"]`).waitFor({ state: 'detached' });
    assert.equal(await target.inputValue(), history.find((item) => item.format !== 'gguf').export_name);
    assert.equal(await page.getAttribute('#benchmark-form', 'aria-busy'), 'true');
    finishBenchmark(status);
    await page.waitForSelector('#benchmark-form[aria-busy=false]');
    assert.equal(await output.evaluate((el) => el.childNodes.length), 0);
    assert.equal(await page.locator('#benchmark-error').evaluate((el) => el.childNodes.length), 0);
    for (const control of [compare, target, prompt, limit, page.locator('#benchmark-chat')]) {
      assert(await control.isEnabled());
    }
    history.push(removed);
  }
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkMethodReadiness(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 } });
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const longRun = 'pretrain-' + 'a'.repeat(70);
  const model = (run_id, which, posttrained = false, context_len = 512) =>
    ({ run_id, which, posttrained, step: 1, config: { context_len, vocab_size: 8192 } });
  const models = [];
  const adapters = [];
  let tokenizer = { ready: true, train_tokens: 513, val_tokens: 512, vocab_size: 8192 };
  const demos = { sft: false, dpo: true, grpo: true };
  const kitData = { sft: { state: 'missing', path: 'data/sft-kit.jsonl' } };
  let hf = false;
  let failed = false;
  let mergeRequest;
  await page.route('**/*', (route) => {
    const { host, pathname } = new URL(route.request().url());
    if (host !== 'studio.test') return route.abort();
    if (!pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname) });
    }
    if (pathname === '/api/checkpoints' && failed) return route.fulfill({ status: 503, json: { detail: 'unavailable' } });
    if (pathname === '/api/lora/merge') {
      mergeRequest = route.request().postDataJSON();
      models.push(model(mergeRequest.run_id, 'latest', true));
      return route.fulfill({ json: {} });
    }
    const replies = {
      '/api/env': { device: 'cpu' }, '/api/checkpoints': models, '/api/runs': [],
      '/api/lora/adapters': adapters, '/api/hf/adapters': { available: hf, adapters: [] },
      '/api/workspace/status': { corpus: { ready: true, docs: 1, bytes: 128 }, tokenizer, demos,
        checkpoints_count: models.length, lora_count: adapters.length, hf_count: 0 },
      '/api/kit/status': { ready: false, datasets: kitData },
    };
    return route.fulfill({ json: replies[pathname] ?? {} });
  });
  const card = page.locator('#job-method');
  const reason = card.locator('.method-reason').first();
  const jobReason = (pattern) => reason.getByText(pattern).waitFor();
  const chooseKind = (kind) => page.locator(`input[name=kind][value="${kind}"]`).check();
  const source = page.locator('#guide-source');
  const type = page.locator('#guide-source-type');
  const matrix = page.locator('#guide-matrix');
  const guideType = (pattern) => type.getByText(pattern).waitFor();
  const badges = () => matrix.locator('.method-badge').allTextContents();
  const refreshTraining = async () => {
    await Promise.all([page.waitForResponse('**/api/workspace/status'), page.click('#runs-refresh')]);
  };
  await page.goto('http://studio.test/#training');
  await jobReason(/両方に 513 トークン以上/);
  assert.match(await card.textContent(), /テキストの続き/);
  assert.doesNotMatch(await card.textContent(), /\b(?:false|undefined)\b/);
  tokenizer.val_tokens = 513;
  await refreshTraining();
  await jobReason(/CPU で実行/);
  await page.locator('input[name=preset][value=micro]').check();
  assert.match(await reason.textContent(), /1,025 トークン以上/);
  await chooseKind('hf-sft');
  assert.match(await reason.textContent(), /uv run --extra hf/);
  await page.fill('#f-model', 'runs/custom/latest.pt');
  assert.equal(await card.locator('.method-badge').textContent(), '対象外');

  await page.click('#tab-guide');
  await page.click('#guide-steps [data-step="4"]');
  await guideType(/^モデル未作成$/);
  assert.deepEqual(await badges(), Array(5).fill('要準備'));
  assert(await page.isDisabled('[data-method=sft]'));
  const explanations = page.locator('.guide-methods article');
  assert.deepEqual(await explanations.locator('h4').allTextContents(), ['SFT', 'LoRA', 'DPO', 'GRPO', 'HF SFT']);
  assert.deepEqual(await explanations.locator('code').allTextContents(),
    ['messages', 'messages', 'prompt / chosen / rejected', 'prompt / answer', 'messages']);
  assert.equal(await explanations.getByText(/学習で目指す変化/).count(), 5);

  adapters.push('adapter-only');
  await page.click('#guide-refresh');
  await guideType(/未マージ LoRA/);
  assert.equal(await source.inputValue(), 'adapter-only/adapter');
  assert.deepEqual(await badges(), ['要マージ', '要マージ', '要マージ', '要マージ', '対象外']);
  const cautionBadge = matrix.locator('.method-badge[data-state=caution]').first();
  for (const theme of ['dark', 'light']) {
    if (theme === 'light') await page.click('#theme-toggle');
    const ratio = await cautionBadge.evaluate((badge) => {
      const { color, backgroundColor } = getComputedStyle(badge);
      const luminance = (value) => value.match(/\d+/g).map((part) => {
        const channel = Number(part) / 255;
        return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
      }).reduce((sum, channel, i) => sum + channel * [0.2126, 0.7152, 0.0722][i], 0);
      const values = [luminance(color), luminance(backgroundColor)];
      return (Math.max(...values) + 0.05) / (Math.min(...values) + 0.05);
    });
    assert(ratio >= 4.5, `${theme} caution badge contrast: ${ratio}`);
  }
  await page.click('#theme-toggle');
  assert.match(await matrix.textContent(), /元モデルと辞書/);
  assert(await page.isDisabled('[data-method=lora]'));
  await page.click('#guide-merge');
  assert.equal(await page.inputValue('#adapter-run'), 'adapter-only');
  await page.waitForSelector('#merge-id:focus');
  await page.click('#merge-form button');
  await page.locator('#merge-status').getByText(/merged \/ latest を保存/).waitFor();
  assert.deepEqual(mergeRequest, { adapter_run: 'adapter-only', run_id: 'merged' });
  await page.click('#tab-guide');
  await guideType(/事後学習済みフルモデル/);
  assert.deepEqual(await badges(), ['実行可', '実行可', '実行可', '実行可', '対象外']);

  adapters.push(longRun);
  models.push(model(longRun, 'latest'), model(longRun, 'best'), model('different', 'latest', true, 1024));
  await page.click('#guide-refresh');
  await source.locator(`option[value="${longRun}/best"]`).waitFor({ state: 'attached' });
  await source.selectOption(longRun + '/best');
  assert.deepEqual(await badges(), ['実行可', '実行可', 'SFT推奨', 'SFT推奨', '対象外']);
  assert.match(await page.textContent('#kit-source-sft'), /\/best$/);
  assert((await page.textContent('#kit-pair')).startsWith(longRun + '/best → '));
  failed = true;
  await page.click('#guide-refresh');
  await guideType(/取得できません/);
  assert.equal(await source.inputValue(), longRun + '/best');
  assert(await page.isDisabled('[data-method=sft]'));
  failed = false;
  await page.click('#guide-refresh');
  await guideType(/事前学習済みフルモデル/);
  assert.equal(await source.inputValue(), longRun + '/best');

  // The first request completes last with an empty list and must not clear the explicit choice.
  let finish;
  const pending = new Promise((resolve) => { finish = resolve; });
  await page.route('**/api/checkpoints', async (route) => {
    await pending;
    await route.fulfill({ json: [] });
  }, { times: 1 });
  await Promise.all([page.waitForRequest('**/api/checkpoints'), page.click('#guide-refresh')]);
  await guideType(/確認中/);
  assert.equal(await source.inputValue(), longRun + '/best');
  await page.click('#guide-refresh');
  await guideType(/事前学習済みフルモデル/);
  const oldReply = page.waitForResponse((reply) => reply.url().endsWith('/api/checkpoints'));
  finish();
  await (await oldReply).finished();
  assert.equal(await source.inputValue(), longRun + '/best');
  assert.match(await type.textContent(), /事前学習済みフルモデル/);

  const auditLayout = async (controls) => {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert(await page.locator(controls).evaluateAll((elements) => elements.length > 0 && elements.every((element) => {
      const box = element.getBoundingClientRect();
      return box.width >= 44 && box.height >= 44;
    })));
    const ratios = await page.locator('.method-badge:visible, .method-reason:visible, #guide-source-type:visible').evaluateAll((elements) => {
      const rgb = (value) => value.match(/[\d.]+/g).map(Number);
      const luminance = ([r, g, b]) => [r, g, b].map((channel) => {
        const s = channel / 255;
        return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
      }).reduce((sum, channel, i) => sum + channel * [0.2126, 0.7152, 0.0722][i], 0);
      return elements.map((element) => {
        let background = element;
        while (getComputedStyle(background).backgroundColor === 'rgba(0, 0, 0, 0)') background = background.parentElement;
        const levels = [getComputedStyle(element).color, getComputedStyle(background).backgroundColor]
          .map((value) => luminance(rgb(value)));
        return (Math.max(...levels) + 0.05) / (Math.min(...levels) + 0.05);
      });
    });
    assert(ratios.length && ratios.every((ratio) => ratio >= 4.5), `Contrast ratios: ${ratios.join(', ')}`);
  };
  for (const width of [375, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    for (let theme = 0; theme < 2; theme++) {
      await auditLayout('#guide-source, #guide-4 button:visible');
      await page.click('#theme-toggle');
    }
  }
  await source.selectOption('hf-base');
  assert.deepEqual(await badges(), ['対象外', '対象外', '対象外', '対象外', '要準備']);
  assert(await page.isDisabled('[data-method=sft]'));
  assert.match(await page.textContent('#kit-source-sft'), new RegExp(longRun + '/latest'));
  const openHF = page.locator('[data-method=hf-sft]');
  await source.focus();
  await page.keyboard.press('Tab');
  assert(await openHF.evaluate((button) => button.matches(':focus-visible')));
  await openHF.press('Enter');
  await page.waitForSelector('#f-model:focus');
  await jobReason(/uv run --extra hf/);
  hf = true;
  await refreshTraining();
  await jobReason(/デモデータが未作成/);
  demos.sft = true;
  await refreshTraining();
  await jobReason(/safetensors.*EOS は未確認/);
  assert.doesNotMatch(await card.textContent(), /\b(?:false|undefined)\b/);
  for (const modelPath of ['data/hf-models/local.pt', 'data/hf-models/local.pt/']) {
    await page.fill('#f-model', modelPath);
    assert.equal(await card.locator('.method-badge').textContent(), '未確認');
    assert.match(await reason.textContent(), /HF フォルダーの実在/);
  }
  await page.fill('#f-model', 'runs/pretrain/latest.pt');
  assert.equal(await card.locator('.method-badge').textContent(), '対象外');

  await chooseKind('sft');
  await page.fill('#f-source', 'adapter-only');
  assert.equal(await card.locator('.method-badge').textContent(), '要マージ');
  await page.fill('#f-source', 'missing');
  assert.match(await reason.textContent(), /一覧にありません/);
  await page.fill('#f-source', longRun);
  await page.selectOption('#f-source_which', 'best');
  assert.match(await reason.textContent(), /辞書の指紋一致は未確認/);
  await page.check('[name=lora]');
  assert.equal(await card.locator('h3').textContent(), 'SFT + LoRA');
  await page.fill('#f-dataset', 'data/sft-kit.jsonl');
  assert.match(await reason.textContent(), /キット教材が未作成/);
  kitData.sft.state = 'invalid';
  await refreshTraining();
  await jobReason(/修復案内/);
  kitData.sft.state = 'unreadable';
  await refreshTraining();
  await jobReason(/読み取れません/);
  kitData.sft.state = 'ready';
  kitData.sft.samples = [];
  await refreshTraining();
  await jobReason(/辞書の指紋一致は未確認/);
  await page.fill('#f-dataset', 'data/' + 'a'.repeat(150) + '.jsonl');
  assert.match(await reason.textContent(), /JSONL の実在・形式は未確認/);
  await chooseKind('dpo');
  assert.equal(await card.locator('h3').textContent(), 'DPO');
  assert.doesNotMatch(await card.textContent(), /実行できます/);
  await page.fill('#f-dataset', 'data/dpo-demo.jsonl');
  assert.match(await card.textContent(), /先に SFT を推奨/);
  await page.fill('#f-reference', 'different');
  assert.match(await reason.textContent(), /モデル構成が一致しません/);
  await page.selectOption('#f-reference_which', 'best');
  assert.match(await reason.textContent(), /参照先の best がありません。latest/);
  await chooseKind('grpo');
  assert.equal(await card.locator('h3').textContent(), 'GRPO');
  await page.fill('#f-reference', '');
  await page.selectOption('#f-reference_which', '');
  await page.fill('#f-dataset', 'data/' + 'a'.repeat(150) + '.jsonl');
  assert.match(await reason.textContent(), /JSONL の実在・形式は未確認/);
  for (const width of [375, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    for (let theme = 0; theme < 2; theme++) {
      await auditLayout('#job-form .segmented span, #job-form select:visible, #job-submit');
      await page.click('#theme-toggle');
    }
  }
  await page.click('#tab-guide');
  await guideType(/HF ベースモデル/);
  await source.selectOption(longRun + '/best');
  models.splice(models.findIndex((c) => c.run_id === longRun && c.which === 'best'), 1);
  await page.click('#guide-refresh');
  await source.locator(`option[value="${longRun}/best"]`).waitFor({ state: 'detached' });
  assert.equal(await source.inputValue(), 'merged/latest');
  await page.click('#tab-training');
  await jobReason(/学習元の best がありません。latest/);

  models.push(model('pretrain', 'latest'));
  const readyTokenizer = tokenizer;
  tokenizer = { ready: false, vocab_size: null };
  await chooseKind('dpo');
  await page.fill('#f-source', 'pretrain');
  await page.selectOption('#f-source_which', 'latest');
  await page.fill('#f-dataset', 'data/dpo-demo.jsonl');
  await refreshTraining();
  await jobReason(/トークナイザーが未準備/);
  assert.equal(await card.locator('.method-badge').textContent(), '要準備');
  assert.doesNotMatch(await card.textContent(), /実行できます/);
  tokenizer = readyTokenizer;
  await refreshTraining();
  await card.getByText(/先に SFT を推奨/).waitFor();
  await page.route('**/api/kit/status', (route) => route.fulfill({ status: 503, json: { detail: 'unavailable' } }));
  await page.fill('#f-dataset', 'data/dpo-kit.jsonl');
  await refreshTraining();
  await jobReason(/キット教材の状態を取得できません/);
  assert.doesNotMatch(await card.textContent(), /実行できます/);
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkExportChat(browser) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  const long = 'a'.repeat(80);
  const make = (export_name, format, precision) => ({ export_name, format, precision,
    run_id: 'base', which: 'best', step: 12, path: 'exports/' + export_name, artifact_bytes: 4096, model: { context_len: 64 } });
  const items = [make('base', 'checkpoint', 'int8'), make(long, 'hf', 'f16'), make('gg', 'gguf', 'q8_0')];
  const checkpoint = (run_id, which = 'latest') => ({ run_id, which, step: 12, config: { context_len: 64 } });
  const replies = {
    '/api/checkpoints': [checkpoint('pretrain')],
    '/api/hf/adapters': { available: true, adapters: [] }, '/api/lora/adapters': [],
    '/api/exports': [], '/api/runs': [],
  };
  let fail, stale;
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url());
    if (url.host !== 'studio.test') return route.abort();
    if (!url.pathname.startsWith('/api/')) return route.fulfill({
      path: path.join(__dirname, '../src/small_llm/web', url.pathname === '/' ? 'index.html' : url.pathname),
    });
    if (url.pathname === fail) return route.fulfill({ status: 500, json: {} });
    if (url.pathname === '/api/exports' && stale === true) {
      return new Promise((resolve) => { stale = () => resolve(route.fulfill({ json: [] })); });
    }
    return route.fulfill({ json: replies[url.pathname] ?? {} });
  });
  // Control EOF independently of the SSE done event.
  await page.addInitScript(() => {
    const original = window.fetch;
    window.sent = [];
    window.fetch = async (url, init) => {
      if (!url.endsWith('/generate/stream')) return original(url, init);
      const body = JSON.parse(init.body);
      window.sent.push({ url, body });
      const before = body.side === 'fp32';
      if (before && window.failure === 'missing') return Response.json({ detail: 'Source checkpoint not found' }, { status: 404 });
      if (before && window.failure === 'source-changed') return Response.json({ detail: 'Source checkpoint changed, re-export the model' }, { status: 422 });
      if (before && window.failure === 'export-missing') return Response.json({ detail: 'Export not found' }, { status: 404 });
      if (before && window.failure === 'export-invalid') return Response.json({ detail: 'Invalid export, re-export the model' }, { status: 422 });
      if (!before && window.failure === 'busy') return Response.json({ detail: 'GPU busy' }, { status: 409 });
      const top = Array.from({ length: 10 }, (_, id) => ({ id, token: 'a', probability: 0.1 }));
      const token = { id: 7, text: before ? '元の文' : '東京'.repeat(60), top };
      return new Response(new ReadableStream({ start(controller) {
        const write = (s) => controller.enqueue(new TextEncoder().encode(s));
        if (body.max_tokens && window.failure !== 'eos') write('event: token\ndata: ' + JSON.stringify(token) + '\n\n');
        if (before || window.failure !== 'cut') write('event: done\ndata: {}\n\n');
        if (before && window.failure === 'wait') {
          window.finish = () => controller.close();
          init.signal.addEventListener('abort', () => controller.error(init.signal.reason));
        } else controller.close();
      } }));
    };
  });
  // Let INT8 render before the initial checkpoint list arrives.
  let releaseCheckpoints;
  const pending = new Promise((resolve) => { releaseCheckpoints = resolve; });
  const delayCheckpoints = async (route) => {
    await pending;
    await route.fallback();
  };
  await page.route('**/api/checkpoints', delayCheckpoints);
  replies['/api/exports'] = [items[0]];
  await page.goto('http://studio.test/#chat');
  const select = page.locator('#ckpt-select');
  await select.locator('option[value="export:base"]').waitFor({ state: 'attached' });
  assert.equal(await select.inputValue(), '');
  assert(await select.isEnabled());
  assert(await page.isDisabled('#gen-send'));
  releaseCheckpoints();
  await page.waitForSelector('#ckpt-select[aria-busy=false]');
  assert.equal(await select.inputValue(), 'pretrain/latest');
  await page.unroute('**/api/checkpoints', delayCheckpoints);

  replies['/api/exports'] = [];
  await page.reload();
  const sent = () => page.evaluate(() => window.sent);
  const prompt = page.locator('#prompt');
  const mode = (name) => page.locator(`#chat-mode input[value="${name}"]`).check();
  const failure = (value) => page.evaluate((v) => { window.failure = v; }, value);
  const send = async () => {
    await page.click('#gen-send');
    await page.waitForSelector('#gen-send:enabled');
  };
  const refresh = async () => {
    await page.click('#chat-refresh');
    await page.waitForSelector('#ckpt-select[aria-busy=false]');
  };
  await page.waitForSelector('#ckpt-select[aria-busy=false]');
  const chatSelects = [select, page.locator('#compare-ckpt')];
  for (const model of chatSelects) {
    assert.equal(await model.getAttribute('data-chosen'), null);
    assert.equal(await model.inputValue(), 'pretrain/latest');
  }
  replies['/api/checkpoints'].unshift(checkpoint('aaa'));
  await refresh();
  for (const model of chatSelects) {
    assert.equal(await model.locator('option').first().getAttribute('value'), 'aaa/latest');
    assert.equal(await model.inputValue(), 'pretrain/latest');
  }
  replies['/api/checkpoints'] = [checkpoint('base', 'best')];
  replies['/api/hf/adapters'].adapters = ['adapter'];
  replies['/api/exports'] = items;
  await refresh();
  assert.equal(await select.inputValue(), 'base/best');
  assert.equal(await chatSelects[1].inputValue(), 'adapter/HF');
  assert.deepEqual(await select.locator('optgroup').evaluateAll((a) => a.map((g) => g.label)),
    ['チェックポイント', 'HF LoRA アダプター', '書き出し済みモデル']);
  assert(await select.locator('[value="export:gg"]').isDisabled());
  await expect(select.locator('option[value="export:base"]')).toHaveText('base · Studio INT8');
  assert.match(await select.textContent(), /Studio で推論不可/);
  assert.equal(await page.locator('#insp-ckpt option[value^="export:"]').count(), 0);
  await prompt.fill('下書き');
  const row = page.locator('#export-history .export-row').nth(1);
  const fits = async () => assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
    [...document.querySelectorAll('.turn, .comparison section, .export-row')].every((el) => el.scrollWidth <= el.clientWidth + 1)));
  for (const compare of [true, false]) {
    for (const keyboard of [true, false]) {
      await page.click('#tab-inspector');
      await page.waitForSelector('#export-history[aria-busy=false]');
      const button = row.getByRole('button', { name: compare ? 'FP32 と比較' : 'チャットで試す' });
      await button.focus();
      const box = await button.boundingBox();
      assert(box.width >= 44 && box.height >= 44);
      if (keyboard) await button.press('Enter');
      else await button.click();
      assert(page.url().endsWith('#chat'));
      assert.equal(await select.inputValue(), 'export:' + long);
      assert.equal(await page.isChecked('#compare-mode'), compare);
      assert(await page.isChecked('#chat-mode [value=chat]'));
      assert(await prompt.evaluate((el) => el === document.activeElement));
      assert.equal(await prompt.inputValue(), '下書き');
      assert.deepEqual(await sent(), []);
    }
  }
  for (const name of ['base', long]) {
    await select.selectOption('export:' + name);
    for (const chat of [false, true]) {
      await mode(chat ? 'chat' : 'complete');
      assert.equal(await page.getAttribute('#s-max_tokens', 'max'), chat ? '61' : '63');
      await prompt.fill(' 東京 ');
      await send();
      const { url, body } = (await sent()).at(-1);
      assert.equal(url, '/api/export/generate/stream');
      assert.deepEqual(body, { export_name: name, chat, side: 'exported', prompt: ' 東京 ',
        max_tokens: 61, top_k: 40, top_p: 0.95, temperature: 0.8, repetition_penalty: 1 });
      assert.equal(await page.locator('.prob').count(), 10);
    }
  }
  assert.equal(await page.evaluate(() => localStorage.getItem('slm-observed')), null);
  await failure('eos');
  await prompt.fill('空');
  await send();
  assert.match(await page.innerText('#gen-meta'), /最初のトークン/);
  await page.press('#s-max_tokens', 'Home');
  await prompt.fill('ゼロ');
  await send();
  assert.match(await page.innerText('#gen-meta'), /最大トークン数 0/);
  await page.press('#s-max_tokens', 'ArrowRight');
  await page.check('#compare-mode');
  assert(!await page.isVisible('#compare-ckpt'));
  assert.match(await page.innerText('#export-info'), /旧書き出し/);
  await expect(page.locator('#compare-note')).toHaveText('同じ設定で順に生成。結果は抽選で変わります。CUDA では自動キャスト。');
  const latest = page.locator('.comparison').last();
  const wait = async () => {
    await failure('wait');
    await prompt.fill('比較');
    await page.click('#gen-send');
    await latest.getByText('元の文').waitFor();
    assert(await select.isDisabled());
    assert.equal((await sent()).at(-1).body.side, 'fp32');
  };
  await wait();
  await page.click('#tab-inspector');
  await page.waitForSelector('#export-history[aria-busy=false]');
  assert(await row.locator('button').first().isDisabled());
  assert.match(await row.innerText(), /生成中/);
  await page.click('#tab-chat');
  await page.evaluate(() => window.finish());
  await page.waitForSelector('#gen-send:enabled');
  const [before, after] = (await sent()).slice(-2);
  assert.deepEqual(after.body, { ...before.body, side: 'exported' });
  assert.match(await latest.innerText(), /Before · 元 FP32.*base.*best.*12/s);
  assert.match(await latest.innerText(), /After · a+ · HF Llama FP16/);
  for (const theme of ['dark', 'light']) {
    if (theme === 'light') await page.click('#theme-toggle');
    for (const [width, height] of [[375, 812], [812, 375], [1280, 900], [640, 450]]) {
      await page.setViewportSize({ width, height });
      await fits();
      const [a, b] = await latest.locator('section').evaluateAll((els) => els.map((el) => el.getBoundingClientRect()));
      assert(width <= 767 ? b.y > a.y && b.x === a.x : b.x > a.x && b.y === a.y);
      await page.click('#tab-inspector');
      await page.waitForSelector('#export-history[aria-busy=false]');
      await fits();
      await row.locator('button').first().focus();
      await page.keyboard.press('Tab');
      assert(await row.locator('button').nth(1).evaluate((el) => el.matches(':focus-visible') && getComputedStyle(el).outlineStyle !== 'none'));
      await page.keyboard.press('Tab');
      assert(await row.locator('button').last().evaluate((el) => el.matches(':focus-visible') && getComputedStyle(el).outlineStyle !== 'none'));
      await page.click('#tab-chat');
    }
  }
  await wait();
  await prompt.fill('新しい下書き');
  await page.keyboard.press('Escape');
  await page.waitForSelector('#gen-send:enabled');
  assert.match(await latest.innerText(), /中断.*未実行/s);
  assert.equal(await prompt.inputValue(), '新しい下書き');
  for (const value of ['missing', 'busy', 'cut', 'ok']) {
    await failure(value);
    await send();
    if (value === 'ok') {
      assert.match(await page.innerText('#gen-meta'), /比較完了/);
      break;
    }
    assert.equal(await prompt.inputValue(), '新しい下書き');
    assert(await page.isVisible('#chat-error[role=alert]'));
    assert.match(await latest.innerText(), value === 'missing' ? /未実行/ : value === 'busy' ? /元の文.*GPU/s : /元の文.*接続.*東京/s);
    if (value === 'missing') assert.match(await page.innerText('#chat-error'), /元のチェックポイント.*単体でも生成できます/s);
  }
  await prompt.fill('新しい質問');
  await failure('source-changed');
  await send();
  assert.match(await page.innerText('#chat-error'), /元のモデルを確認できません.*単体でも生成できます/s);
  for (const [value, title] of [['export-missing', /書き出し済みモデルが見つかりません/],
    ['export-invalid', /書き出し済みモデルを読み込めません/]]) {
    await failure(value);
    const requests = (await sent()).length;
    await send();
    const attempts = (await sent()).slice(requests);
    assert.deepEqual(attempts.map(({ body }) => body.side), ['fp32']);
    assert.match(await latest.innerText(), /未実行/);
    const error = await page.innerText('#chat-error');
    assert.doesNotMatch(error, /元のチェックポイント|元のモデル|単体でも生成できます/);
    assert.match(error, title);
  }
  for (fail of ['/api/checkpoints', '/api/exports', '/api/hf/adapters']) {
    await refresh();
    assert.equal(await select.inputValue(), 'export:' + long);
    if (fail.endsWith('adapters')) assert.match(await page.innerText('.chat-settings .hf-hint'), /利用状況を取得できません/);
    else assert.match(await page.innerText('#model-status'), /取得に失敗/);
  }
  fail = null;
  replies['/api/hf/adapters'].available = false;
  await refresh();
  assert(await select.locator('[value="export:' + long + '"]').isDisabled());
  assert(await page.isDisabled('#gen-send'));
  await select.selectOption('export:base');
  stale = true;
  await Promise.all([page.waitForRequest('**/api/exports'), page.click('#chat-refresh')]);
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await page.waitForSelector('#ckpt-select[aria-busy=false]');
  await stale();
  assert.equal(await select.inputValue(), 'export:base');
  items.shift();
  await refresh();
  assert.equal(await select.inputValue(), '');
  assert.match(await page.innerText('#model-status'), /選び直し/);
  assert(await page.isDisabled('#gen-send'));
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkEvaluation(browser) {
  const context = await browser.newContext({ viewport: { width: 375, height: 812 } });
  const page = await context.newPage();
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write'], { origin: 'http://localhost' });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  const checkpoints = ['pretrain', 'sft', 'dpo', 'grpo'].map((run_id, i) =>
    ({ run_id, which: i ? 'latest' : 'best', step: 12, config: { context_len: 64 } }));
  const exported = { ...checkpoints[0], export_name: 'a'.repeat(80), format: 'checkpoint',
    precision: 'int8', model: { context_len: 64 }, path: 'exports/test', artifact_bytes: 4096 };
  const html = '<img src=x onerror=alert(1)>';
  const sent = [];
  let available = [], exports = [], failure, release;
  await page.route('**/*', async (route) => {
    const url = new URL(route.request().url());
    if (url.host !== 'localhost') return route.abort();
    if (!url.pathname.startsWith('/api/')) return route.fulfill({
      path: path.join(__dirname, '../src/small_llm/web', url.pathname === '/' ? 'index.html' : url.pathname),
    });
    if (url.pathname !== '/api/eval') {
      if (failure === url.pathname) return route.fulfill({ status: 500, json: {} });
      const replies = { '/api/checkpoints': available, '/api/exports': exports, '/api/runs': [],
        '/api/hf/adapters': { available: true, adapters: ['hf'] }, '/api/lora/adapters': [] };
      return route.fulfill({ json: replies[url.pathname] ?? {} });
    }
    assert.equal(route.request().method(), 'POST');
    const body = route.request().postDataJSON();
    sent.push(body);
    if (failure === 'busy') {
      await new Promise((resolve) => { release = resolve; });
      return route.fulfill({ status: 409, json: { detail: 'GPU busy' } });
    }
    if (failure === 'network') return route.abort();
    const model = body.export_name ? exported : available.find((c) => c.run_id === body.run_id);
    const ok = { status: 'ok', sha256: 'b'.repeat(64) };
    return route.fulfill({ json: {
      model: { ...model, tokenizer: 'c'.repeat(64), context_len: 64 }, device: 'cpu', val_batches: 2,
      metrics: {
        perplexity: sent.length === 1 ? { status: 'skipped', window: 64, reason: { message: '検証データなし' } }
          : { ...ok, file: 'data/val.bin', perplexity: 2, val_loss: 0.69, window: 64, batches: 2, tokens: 128 },
        dpo: { ...ok, file: 'data/dpo-kit.jsonl', win_rate: 0, wins: 0, total: 2, mean_margin: -1 },
        grpo: { ...ok, file: 'data/grpo-demo.jsonl', accuracy: 0.5, correct: 1, total: 2, max_tokens: 16,
          examples: [{ prompt: '1+1', expected: '2', generated: '２', correct: true },
            { prompt: '2+2', expected: '4', generated: html, correct: false }] },
      },
    } });
  });
  await page.goto('http://localhost/#inspector');
  const select = page.locator('#eval-model');
  const submit = page.locator('#eval-submit');
  const clear = page.locator('#eval-clear');
  const rows = page.locator('#eval-rows tr');
  const preview = page.locator('#eval-preview');
  const status = page.locator('#eval-status');
  const refresh = async () => {
    await page.click('#eval-refresh');
    await expect(page.locator('#eval-form')).toHaveAttribute('aria-busy', 'false');
  };
  await expect(status).toContainText('学習');
  await expect(submit).toBeDisabled();
  available = checkpoints;
  exports = [exported, ...['gguf', 'hf'].map((format) => ({ ...exported, format, export_name: format, precision: 'f16' }))];
  failure = '/api/exports';
  await refresh();
  await expect(status).toContainText('一覧を更新');
  failure = null;
  await refresh();
  await expect(select.locator('option')).toHaveCount(5);
  await page.fill('#eval-batches', '2');
  for (const [i, { run_id, which }] of checkpoints.entries()) {
    await select.selectOption(run_id + '/' + which);
    await submit.press('Enter');
    await expect(rows).toHaveCount(i + 1);
    assert.deepEqual(sent.at(-1), { run_id, which, val_batches: 2 });
  }
  await expect(rows.first()).toContainText('検証データなし');
  await expect(rows.first()).toContainText('0.00%');
  await expect(rows.last()).toContainText('loss 0.690');
  const key = 'export:' + exported.export_name;
  await select.selectOption(key);
  await refresh();
  await expect(select).toHaveValue(key);
  await submit.click();
  await expect(rows).toHaveCount(5);
  assert.deepEqual(sent.at(-1), { export_name: exported.export_name, val_batches: 2 });
  for (failure of ['busy', 'network']) {
    await submit.click();
    if (failure === 'busy') {
      await expect.poll(() => Boolean(release)).toBe(true);
      await expect(submit).toBeDisabled();
      await expect(clear).toBeDisabled();
      await expect(page.locator('#eval-form')).toHaveAttribute('aria-busy', 'true');
      release();
    }
    await expect(page.locator('#eval-error')).toContainText(failure === 'busy' ? 'GPU' : '接続');
    await expect(select).toHaveValue(key);
    await expect(rows).toHaveCount(5);
  }
  failure = null;
  await submit.click();
  await expect(rows).toHaveCount(6);
  await expect(page.locator('#eval-error')).toBeEmpty();
  const records = () => page.evaluate(() => Object.keys(localStorage)
    .filter((key) => key.startsWith('small_llm_eval_item_v1:'))
    .map((key) => JSON.parse(localStorage.getItem(key)))
    .sort((a, b) => a.created_at - b.created_at || a.id.localeCompare(b.id)));
  const saved = async () => (await records()).map(({ entry }) => entry);
  assert.equal(await page.evaluate(() => localStorage.getItem('small_llm_eval_history_v1')), null);
  assert.equal((await saved()).length, 6);
  assert((await saved()).every(({ recorded_at }) => new Date(recorded_at).toISOString() === recorded_at));
  for (const width of [375, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    for (const theme of ['light', 'dark']) {
      if (await page.locator('html').getAttribute('data-theme') !== theme) await page.click('#theme-toggle');
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
      const region = page.locator('#eval-results');
      const titleBox = await region.getByRole('heading', { name: /^評価結果の比較/ }).boundingBox();
      const toolbarBox = await region.getByRole('group', { name: '評価結果のエクスポート' }).boundingBox();
      assert(titleBox.y + titleBox.height <= toolbarBox.y);
      await region.focus();
      await page.keyboard.press('Tab');
      await expect(page.locator('#eval-copy')).toBeFocused();
      await page.keyboard.press('Tab');
      await expect(page.locator('#eval-download')).toBeFocused();
      await page.keyboard.press('Tab');
      await expect(rows.first().locator('button')).toBeFocused();
      await page.keyboard.press('Enter');
      await expect(preview).toBeFocused();
      for (const text of ['#1 pretrain', '○ 正解', '× 不正解', html]) {
        await expect(preview).toContainText(text);
      }
      await expect(preview.getByRole('heading', { name: '算数の採点（先頭 2 件）' })).toBeVisible();
      const details = preview.locator('details');
      const summary = details.locator('summary');
      const hashes = details.locator('code');
      await expect(summary).toHaveText('評価条件・SHA-256 詳細');
      await expect(hashes.first()).toBeHidden();
      const fields = preview.locator('.eval-example dl');
      await expect(fields.first().locator('dt')).toHaveText(['問題', '期待値', '生成文']);
      await expect(fields.first().locator('dd')).toHaveText(['1+1', '2', '２']);
      await expect(fields.last().locator('dd code')).toHaveText(html);
      const offsets = await fields.locator('dd').evaluateAll((values) =>
        values.map((value) => value.getBoundingClientRect().x));
      assert.equal(new Set(offsets).size, 1);
      await page.keyboard.press('Tab');
      await expect(summary).toBeFocused();
      await page.keyboard.press('Enter');
      await expect(hashes.first()).toBeVisible();
      await expect(details.locator('p').first()).toHaveText('cpu · context 64 · 検証バッチ上限 2');
      await expect(hashes).toHaveText([
        'tokenizer SHA-256 ' + 'c'.repeat(64),
        'data/dpo-kit.jsonl · SHA-256 ' + 'b'.repeat(64),
        'data/grpo-demo.jsonl · SHA-256 ' + 'b'.repeat(64),
      ]);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await expect(preview.locator('img')).toHaveCount(0);
      await rows.last().locator('button').press('Enter');
      await expect(preview).toContainText('#6 ' + exported.export_name);
      await expect(hashes.first()).toBeHidden();
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      if (width === 375) {
        assert(await region.evaluate((el) => el.scrollWidth <= el.clientWidth));
        const name = rows.nth(4).locator('.eval-model-name');
        await expect(name).toHaveAttribute('title', /^#5 a{80}/);
        await expect(name).toHaveCSS('text-overflow', 'ellipsis');
        await expect(name).toHaveCSS('white-space', 'nowrap');
        assert(await name.evaluate((el) => el.scrollWidth > el.clientWidth));
        for (const index of [4, 5]) {
          const row = rows.nth(index);
          await expect(row.locator('small').first()).toContainText(' · ');
        }
        const edges = await rows.evaluateAll((items) => items.map((row) => {
          const right = (selector) => row.querySelector(selector).getBoundingClientRect().right;
          return { title: right('.eval-model-name'), button: right('button') };
        }));
        edges.forEach(({ title, button }, i) => {
          assert(Math.abs(title - button) <= 1,
            `${theme} #${i + 1}: title ${title}, button ${button}`);
        });
        await region.screenshot({ path: `/tmp/slm-eval-r7-${theme}.png` });
      }
      assert(await page.locator('#eval-panel :is(button, input, select, summary)').evaluateAll((els) =>
        els.every((el) => el.offsetWidth >= 44 && el.offsetHeight >= 44)));
    }
  }
  exports = [];
  await refresh();
  await expect(status).toContainText('選び直し');
  await expect(submit).toBeDisabled();
  await select.selectOption('sft/latest');
  await expect(submit).toBeEnabled();
  await page.reload();
  await expect(rows).toHaveCount(6);
  await expect(rows.first()).toContainText('検証データなし');
  await expect(rows.first().locator('time')).toHaveAttribute('datetime', (await saved())[0].recorded_at);
  await page.locator('#eval-copy').click();
  await expect(page.locator('#eval-export-status')).toHaveText('Markdown をコピーしました。');
  const clipboard = await page.evaluate(() => navigator.clipboard.readText());
  assert(clipboard.startsWith('| # | 日時 | モデル | Perplexity | DPO 勝率 | GRPO 正答率 |'));
  assert(clipboard.includes('| 6 |') && clipboard.includes('スキップ（検証データなし）'));
  const downloaded = page.waitForEvent('download');
  await page.locator('#eval-download').click();
  const download = await downloaded;
  assert.match(download.suggestedFilename(), /^small-llm-eval-\d{8}-\d{6}\.csv$/);
  const csv = await fs.readFile(await download.path(), 'utf8');
  assert(csv.startsWith('\uFEFF#,日時,モデル,Perplexity,DPO 勝率,GRPO 正答率\r\n'));
  assert.equal(csv.trimEnd().split('\r\n').length, 7);
  const other = await page.context().newPage();
  await other.route('http://localhost/', (route) => route.fulfill({ body: '<html></html>', contentType: 'text/html' }));
  await other.goto('http://localhost/');
  const history = await records();
  await other.evaluate(() => localStorage.clear());
  await expect(rows).toHaveCount(0);
  await expect(page.locator('#eval-results')).toBeHidden();
  await other.evaluate((items) => {
    for (const item of items) localStorage.setItem('small_llm_eval_item_v1:' + item.id, JSON.stringify(item));
  }, history);
  await expect(rows).toHaveCount(6);
  await other.close();
  await rows.first().locator('button').click();
  await expect(preview).toBeVisible();
  await clear.click();
  await expect(rows).toHaveCount(0);
  await expect(preview).toBeEmpty();
  await expect(preview).toBeHidden();
  assert.deepEqual(await saved(), []);
  assert(await page.evaluate(() => Object.keys(localStorage).some((key) =>
    key.startsWith('small_llm_eval_clear_v1:') && Number(localStorage.getItem(key)) > 0)));
  await page.reload();
  await expect(page.locator('#eval-results')).toBeHidden();
  await expect(rows).toHaveCount(0);
  assert.deepEqual(errors, []);
  await context.close();
}

async function checkRunComparison(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 }, reducedMotion: 'reduce' });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const long = 'run-' + 'a'.repeat(76);
  const ids = [long, 'run-b', 'run-c', 'run-d', 'run-e', 'zero', 'missing'];
  let runs = ids.map((run_id) => ({ run_id, has_metrics: run_id !== 'missing', step: run_id === 'zero' ? 0 : 6 }));
  const calls = [];
  const delayed = new Map();
  let hold = true;
  await page.route('**/*', async (route) => {
    const { host, pathname } = new URL(route.request().url());
    if (host !== 'studio.test') return route.abort();
    if (!pathname.startsWith('/api/')) return route.fulfill({
      path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname),
    });
    if (route.request().method() === 'DELETE') {
      runs = runs.filter(({ run_id }) => pathname !== '/api/runs/' + run_id);
      return route.fulfill({ json: { deleted: true } });
    }
    const match = pathname.match(/^\/api\/runs\/([^/]+)\/metrics$/);
    if (match) {
      const id = match[1];
      calls.push(id);
      if (hold) return new Promise((resolve) => delayed.set(id, async () => {
        await route.fulfill({ json: [{ step: 1, loss: 4, val_loss: 3 }, { step: 6, loss: 1, val_loss: 1 }] });
        resolve();
      }));
      const losses = {
        'run-b': [null, 2.5, null, null, null, 2],
        'run-c': [3, 3.2, 2.6, 2, 1.3, 0.5],
        'run-d': [2, 1.8, 2.6, 2.9, 2.2, 1.5],
      }[id] ?? [4, null, null, null, null, 1];
      return route.fulfill({ json: losses.map((loss, i) => ({ step: i + 1, loss,
        val_loss: id === 'run-b' ? null : i === 5 ? 1 : loss })).filter(({ loss }) => loss !== null) });
    }
    return route.fulfill({ json: ({
      '/api/runs/summary': runs, '/api/runs': [], '/api/checkpoints': [],
      '/api/lora/adapters': [], '/api/exports': [], '/api/hf/adapters': { available: false, adapters: [] },
    })[pathname] ?? {} });
  });
  await page.goto('http://studio.test/#training');
  const check = (id) => page.getByRole('checkbox', { name: id + ' を比較', exact: true });
  const plot = page.locator('#run-compare-plot');
  const svg = plot.locator(':scope > svg');
  const paths = svg.locator('path.series');
  const tip = plot.locator('.tooltip');
  const legend = page.locator('#run-compare-legend');
  const status = page.locator('#run-compare-status');
  const clear = page.locator('#run-compare-clear');
  const train = page.getByRole('button', { name: 'Train Loss' });
  const val = page.getByRole('button', { name: 'Val Loss' });
  await expect(status).toContainText('2 件以上');
  await expect(check('zero')).toBeDisabled();
  await expect(check('missing')).toBeDisabled();
  await check(long).check();
  await expect.poll(() => delayed.has(long)).toBe(true);
  // The newly selected Run is drawn while the first request is still pending.
  hold = false;
  await check('run-b').check();
  await expect(paths).toHaveCount(1);
  await expect(svg.locator('.series-run-1')).toBeVisible();
  await expect(status).toContainText('読み込み中');
  assert.deepEqual(calls, [long, 'run-b']);
  await delayed.get(long)();
  await expect(paths).toHaveCount(2);
  await expect(legend.locator('li').first()).toContainText('最新 1.000 · 2 ステップ');
  await expect(legend.locator('strong').first()).toHaveAttribute('title', long);
  const oldCalls = calls.length;
  await val.click();
  await expect(val).toHaveAttribute('aria-pressed', 'true');
  await expect(train).toHaveAttribute('aria-pressed', 'false');
  await expect(paths).toHaveCount(1);
  await expect(legend.locator('li').nth(1)).toContainText('最新 未計測 · 0 ステップ');
  await train.click();
  await expect(paths).toHaveCount(2);
  assert.equal(calls.length, oldCalls);
  await svg.press('Home');
  await expect(tip).toContainText('step 1');
  await expect(tip).toContainText('run-b 未計測');
  await svg.press('ArrowRight');
  await expect(tip).toContainText('step 2');
  await svg.press('End');
  await expect(tip).toContainText('step 6');
  await svg.press('ArrowLeft');
  await expect(tip).toContainText('step 2');
  await expect(svg.locator('.crosshair')).toHaveCount(1);
  await expect(svg.locator('.crosshair')).toHaveCSS('stroke-width', '1px');
  await svg.press('Escape');
  await expect(tip).toBeHidden();
  await expect(svg.locator('.crosshair')).toHaveCount(0);
  await svg.hover();
  await expect(tip).toBeVisible();
  await check('run-c').check();
  await check('run-d').check();
  await expect(paths).toHaveCount(4);
  await expect(check('run-e')).toBeDisabled();
  await expect(status).toContainText('上限の 4 件');
  for (const theme of ['dark', 'light']) {
    if (await page.locator('html').getAttribute('data-theme') !== theme) await page.click('#theme-toggle');
    assert(await page.evaluate(() => document.documentElement.scrollWidth === innerWidth));
    assert(await page.locator('#run-compare-card, #run-summary').evaluateAll((items) =>
      items.every((el) => el.scrollWidth <= el.clientWidth)));
    assert(await page.locator('#run-compare-card button, #runs-table :is(button, input)').evaluateAll((items) =>
      items.every((el) => el.offsetWidth >= 44 && el.offsetHeight >= 44)));
    const styles = (items) => items.map((el) => {
      const { stroke, strokeDasharray, strokeDashoffset } = getComputedStyle(el);
      return [stroke, strokeDasharray, strokeDashoffset];
    });
    const seriesStyles = await paths.evaluateAll(styles);
    const [strokes, dashes, offsets] = seriesStyles[0].map((_, i) => seriesStyles.map((style) => style[i]));
    assert.equal(new Set(strokes).size, 4);
    assert.equal(new Set(dashes).size, 4);
    assert.equal(new Set(offsets).size, 4);
    assert.deepEqual(await legend.locator('.series').evaluateAll(styles), seriesStyles);
    for (const [i, shape] of ['circle', 'rect', 'polygon', 'polygon'].entries()) {
      await expect(svg.locator(`${shape}.dot-run-${i}`)).toHaveCount(2);
      await expect(legend.locator(`${shape}.dot-run-${i}`)).toHaveCount(1);
    }
    const endpoints = await paths.evaluateAll((items) => items.map((path) => {
      const point = path.getPointAtLength(path.getTotalLength());
      return point.y;
    }));
    const [top, bottom] = await svg.locator('.grid-line').evaluateAll((lines) =>
      [lines.at(-1), lines[0]].map((line) => line.y1.baseVal.value));
    [1, 2, 0.5, 1.5].forEach((loss, i) =>
      assert(Math.abs(endpoints[i] - (bottom - loss / 4 * (bottom - top))) < 0.01));
    await page.locator('#run-compare-card').screenshot({ path: `/tmp/slm-compare-r5-${theme}.png` });
    const name = legend.locator('strong').first();
    await expect(name).toHaveCSS('text-overflow', 'ellipsis');
    await expect(name).toHaveCSS('white-space', 'nowrap');
    assert(await name.evaluate((el) => el.scrollWidth > el.clientWidth));
    await expect(legend.locator('.run-compare-stats').first()).toHaveCSS('white-space', 'nowrap');
  }
  await val.click();
  await expect(paths).toHaveCount(3);
  await expect(status).toContainText('重なっている点');
  await expect(svg.locator('circle.dot-run-0').last()).toHaveAttribute('r', '7');
  if (await page.locator('html').getAttribute('data-theme') !== 'dark') await page.click('#theme-toggle');
  await page.locator('#run-compare-card').screenshot({ path: '/tmp/slm-compare-r5-overlap-dark.png' });
  await train.click();
  await page.locator('#runs-table tr[data-run="run-d"]').getByRole('button', { name: '削除' }).click();
  await page.locator('#delete-confirm').click();
  await expect(check('run-d')).toHaveCount(0);
  await expect(paths).toHaveCount(3);
  await expect(check('run-e')).toBeEnabled();
  await clear.click();
  await expect(plot).toBeHidden();
  await expect(paths).toHaveCount(0);
  await expect(legend).toBeHidden();
  await expect(clear).toBeDisabled();
  await expect(page.locator('#runs-table :checked')).toHaveCount(0);
  await expect(status).toContainText('2 件以上');
  await check(long).check();
  await expect(paths).toHaveCount(1);
  await expect(status).toContainText('1 件でもプレビュー');
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkRunManagement(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 } });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  const long = 'z'.repeat(80);
  const config = { run_id: long, resume: true, source: 'base', source_which: 'best', preset: 'micro',
    dataset: 'data/example.jsonl', max_steps: 24, seed: 0, compile: true, lr: 0.00009,
    lora: { rank: 4, alpha: 2, dropout: 0, targets: ['attn.out'] } };
  let rows = [
    { run_id: 'a', has_metrics: true },
    { run_id: long, kind: 'sft', has_metrics: true, config, loss: 0, val_reward: 0 },
    { run_id: long.slice(2) + '-2', has_metrics: false },
  ];
  let exports = [{ run_id: long, export_name: long, path: 'exports/' + long, which: 'latest',
    format: 'checkpoint', precision: 'int8', model: { context_len: 64 }, step: 1, artifact_bytes: 10 }];
  const posts = [], deletes = [];
  let delay, release, pendingDelete, busy = true;
  await page.addInitScript(() => {
    window.sources = [];
    window.EventSource = class extends EventTarget {
      constructor() { super(); window.sources.push(this); }
      close() { this.closed = true; }
    };
  });
  await page.route('**/*', async (route) => {
    const request = route.request();
    const { host, pathname, search } = new URL(request.url());
    if (host !== 'studio.test') return route.abort();
    if (!pathname.startsWith('/api/')) return route.fulfill({
      path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname),
    });
    if (request.method() === 'DELETE') {
      deletes.push(pathname);
      if (pendingDelete) return pendingDelete(route);
      if (busy) return route.fulfill({ status: 409, json: { detail: 'GPU busy' } });
      if (pathname === '/api/runs/' + long) rows = rows.filter((r) => r.run_id !== long);
      if (pathname === '/api/exports/' + long) exports = [];
      return route.fulfill({ json: { deleted: true } });
    }
    if (request.method() === 'POST') {
      posts.push({ pathname, search, body: request.postDataJSON() });
      if (posts.length === 2) return route.fulfill({
        json: { job_id: 'copy', status: 'completed', run_id: posts[1].body.run_id },
      });
      return route.fulfill({ status: 409, json: { detail: 'run already exists' } });
    }
    if (pathname.endsWith('/metrics')) {
      if (delay) await new Promise((resolve) => { release = resolve; });
      return route.fulfill({ json: [{ step: pathname.includes('/a/') ? 23 : 7, loss: 0, tokens_per_second: 1, vram: 0, lr: 0 }] });
    }
    return route.fulfill({ json: ({
      '/api/runs/summary': rows, '/api/runs': rows.filter((r) => r.has_metrics).map((r) => r.run_id),
      '/api/checkpoints': rows.some((r) => r.run_id === long)
        ? [{ run_id: long, which: 'latest', config: { context_len: 64 }, step: 1 }] : [],
      '/api/hf/adapters': { available: true, adapters: [] }, '/api/lora/adapters': [], '/api/exports': exports,
    })[pathname] ?? {} });
  });
  await page.goto('http://studio.test/#training');
  const row = page.locator('#run-summary tbody tr').nth(1);
  const step = page.locator('#readouts dd').first();
  await expect(step).toHaveText('7');
  await expect(row).toContainText('0.000');
  const fits = async () => {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert(await page.locator('#run-summary button:visible, #delete-dialog button:visible, .export-actions button:visible')
      .evaluateAll((items) => items.every((el) => el.offsetWidth >= 44 && el.offsetHeight >= 44)));
  };
  await fits();
  assert(await page.locator('#run-summary').evaluate((el) => el.scrollHeight <= el.clientHeight));
  assert(await row.locator('button').evaluateAll((buttons) => {
    const boxes = buttons.map((btn) => btn.getBoundingClientRect());
    return boxes.every((box, i) => !i || box.left - boxes[i - 1].right >= 8 || box.top - boxes[i - 1].bottom >= 8);
  }));
  await page.click('#theme-toggle');
  await fits();
  await page.setViewportSize({ width: 1600, height: 900 });
  await fits();
  assert(await page.locator('#run-summary').evaluate((el) => {
    const [head, body] = el.querySelectorAll('tr');
    return [1, 2, 8].every((i) => [head, body].every((tr) => getComputedStyle(tr.cells[i]).textAlign === 'left'))
      && body.querySelector('button').getBoundingClientRect().left - body.cells[7].getBoundingClientRect().right >= 20;
  }));
  await page.setViewportSize({ width: 375, height: 812 });
  await page.locator('#run-summary tbody tr').first().getByText('表示').click();
  await expect(step).toHaveText('23');
  await page.waitForFunction(() => window.sources.length === 2);
  delay = true;
  await page.selectOption('#run-select', 'a');
  await expect.poll(() => Boolean(release)).toBe(true);
  delay = false;
  await row.getByText('表示').click();
  await page.waitForFunction(() => window.sources.length === 3);
  release();
  await page.evaluate(() => {
    const [, stale, current] = window.sources;
    current.onopen();
    stale.onerror();
    stale.dispatchEvent(new MessageEvent('metric', { data: '{"step":99}' }));
  });
  await expect(page.locator('#live')).toHaveText('ライブ更新中');
  await page.evaluate(() => { window.sources[2].onerror(); window.sources[1].onopen(); });
  await expect(page.locator('#live')).not.toHaveText('ライブ更新中');
  await expect(step).toHaveText('7');
  await row.getByText('設定コピー').click();
  assert.deepEqual(posts, []);
  const id = long.slice(2) + '-3';
  assert.equal(await page.inputValue('#f-run_id'), id);
  await page.click('#job-submit');
  await expect(page.locator('#f-run_id')).toHaveAttribute('aria-invalid', 'true');
  assert.equal(await page.inputValue('#f-run_id'), id);
  assert.equal(posts.length, 1);
  assert.equal(posts[0].pathname + posts[0].search, '/api/jobs/sft?fresh=true');
  for (const [key, value] of Object.entries({ ...config, run_id: id, resume: false })) {
    assert.deepEqual(posts[0].body[key], value, key);
  }
  const resume = page.locator('#job-form [name=resume]');
  const note = page.locator('#clone-note');
  await expect(resume).toBeDisabled();
  await expect(note).toBeVisible();
  await page.fill('#f-run_id', 'retry');
  await page.click('#job-submit');
  await expect(resume).toBeEnabled();
  await expect(note).toBeHidden();
  await expect(note).toHaveText('');
  assert.equal(posts[1].search, '?fresh=true');
  await page.click('#advanced summary');
  await resume.check();
  await page.click('#job-submit');
  await expect(page.locator('#f-run_id')).toHaveAttribute('aria-invalid', 'true');
  assert.equal(posts[2].search, '');
  assert.equal(posts[2].body.resume, true);

  // Force a close during DELETE, even if the browser normally blocks Escape.
  for (const status of [409, 200]) {
    const held = new Promise((resolve) => { pendingDelete = resolve; });
    await page.locator('#run-summary tbody tr').first().getByText('削除').click();
    await expect(page.locator('#delete-scope')).toContainText('他の Run');
    await page.evaluate(() => {
      window.oldDeletion = document.querySelector('#delete-confirm').onclick();
      document.querySelector('#delete-dialog').close();
    });
    const request = await held;
    pendingDelete = null;
    await row.getByText('削除').click();
    await expect(page.locator('#delete-confirm')).toBeEnabled();
    await page.locator('#delete-confirm').focus();
    await request.fulfill({ status, json: status === 409 ? { detail: 'GPU busy' } : { deleted: true } });
    await page.evaluate(() => window.oldDeletion);
    await expect(page.locator('#delete-dialog')).toBeVisible();
    await expect(page.locator('#delete-name')).toHaveText('runs/' + long + '/');
    await expect(page.locator('#delete-error')).toHaveText('');
    await expect(page.locator('#delete-confirm')).toBeFocused();
    await page.click('#delete-cancel');
  }

  for (const type of ['runs', 'exports']) {
    const run = type === 'runs';
    if (!run) {
      await page.click('#tab-inspector');
      await expect(page.locator('.export-compare')).toBeDisabled();
      await expect(page.locator('.export-chat')).toBeEnabled();
    }
    const trigger = (run ? row : page.locator('.export-row')).getByText('削除', { exact: true });
    const dialog = page.locator('#delete-dialog');
    const cancel = page.locator('#delete-cancel');
    const submit = page.locator('#delete-confirm');
    const count = deletes.length;
    for (const method of ['cancel', 'escape', 'backdrop']) {
      await trigger.click();
      await expect(cancel).toBeFocused();
      await expect(dialog).toContainText(type + '/' + long);
      await fits();
      if (method === 'cancel') await cancel.click();
      if (method === 'escape') await page.keyboard.press('Escape');
      if (method === 'backdrop') await page.mouse.click(2, 2);
      await expect(dialog).toBeHidden();
      await expect(trigger).toBeFocused();
    }
    assert.equal(deletes.length, count);
    busy = true;
    await trigger.click();
    await submit.evaluate((el) => { el.click(); el.click(); });
    await expect(page.locator('#delete-error')).toContainText('処理中');
    assert.equal(deletes.length, count + 1);
    busy = false;
    await submit.click();
    await expect(dialog).toBeHidden();
    await expect(page.locator(run ? '#runs-refresh' : '#export-refresh')).toBeFocused();
    assert.deepEqual(deletes.slice(count), Array(2).fill('/api/' + type + '/' + long));
    if (run) {
      assert(await page.evaluate(() => window.sources[2].closed));
      await expect(step).toHaveText('23');
      await expect(page.locator('#run-select')).toHaveValue('a');
    } else await expect(page.locator('.export-row')).toHaveCount(0);
  }
  assert.deepEqual(errors, []);
  await page.close();
}

async function checkDatasets(browser) {
  const page = await browser.newPage({ viewport: { width: 375, height: 812 }, reducedMotion: 'reduce' });
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  const datasets = [{ name: 'corpus', path: 'data/corpus.jsonl', bytes: 20, builtin: false }];
  const replies = {
    '/api/datasets': { datasets }, '/api/checkpoints': [], '/api/runs': [],
    '/api/lora/adapters': [], '/api/hf/adapters': { available: false, adapters: [] },
    '/api/workspace/status': { corpus: { ready: false }, tokenizer: {}, demos: {}, checkpoints_count: 0 },
  };
  const sample = '<img src=x onerror=alert(1)>' + 'x'.repeat(470);
  const unsafe = sample.slice(0, 28);
  const records = {
    pretrain: { text: unsafe },
    sft: { messages: [{ role: 'system', content: '指示' }, { role: 'user', content: unsafe }, { role: 'assistant', content: '回答' }] },
    dpo: { prompt: unsafe, chosen: '良い例', rejected: '悪い例' },
    grpo: { prompt: unsafe, answer: '正解' },
  };
  const imports = [];
  await page.route('**/*', route => {
    const request = route.request();
    const { host, pathname } = new URL(request.url());
    if (host !== 'studio.test') return route.abort();
    if (!pathname.startsWith('/api/')) {
      return route.fulfill({ path: path.join(__dirname, '../src/small_llm/web', pathname === '/' ? 'index.html' : pathname) });
    }
    if (pathname === '/api/datasets/validate') {
      const body = request.postDataJSON();
      if (body.content === 'bad') return route.fulfill({ status: 422,
        json: { detail: { line: 2, field: 'messages', message: '配列が必要です。', code: 'messages' } } });
      const long = body.kind === 'pretrain';
      const preview = [
        { line: 1, sample: long ? '{"text":"' + sample.slice(0, 491) : JSON.stringify(records[body.kind]), truncated: long },
        { line: 2, sample, truncated: true },
      ];
      const excerpts = long ? { 1: [['text', sample]] } : {};
      return route.fulfill({ json: { kind: body.kind, rows: 2, bytes: 1200, preview, excerpts } });
    }
    if (pathname === '/api/datasets/import') {
      const body = request.postDataJSON();
      imports.push(body);
      const item = { name: body.name, path: 'data/' + body.name + '.jsonl', bytes: 1200, builtin: false };
      if (!body.overwrite) datasets.push(item);
      return route.fulfill({ status: body.overwrite ? 200 : 201, json: { ...item, kind: body.kind, rows: 2, replaced: body.overwrite } });
    }
    return route.fulfill({ json: replies[pathname] ?? {} });
  });
  const el = id => page.locator('#dataset-' + id);
  const checkPinned = async (action) => {
    const scroll = el('scroll');
    const initial = await scroll.evaluate(node => node.scrollTop);
    const buttons = [el('close'), el('validate'), el(action)];
    const bounds = async () => Promise.all(buttons.map(button => button.boundingBox()));
    const before = await bounds();
    for (const end of [false, true]) {
      await scroll.evaluate((node, end) => { node.scrollTop = end ? node.scrollHeight : 0; }, end);
      assert.deepEqual(await bounds(), before);
      for (const button of buttons) await expect(button).toBeInViewport({ ratio: 1 });
      assert(await scroll.evaluate(node => node.scrollWidth <= node.clientWidth));
    }
    await scroll.evaluate((node, top) => { node.scrollTop = top; }, initial);
  };
  const checkPreview = async labels => {
    await expect(el('status')).toContainText('✓ 検証済み · 2 件');
    const card = el('preview').locator('.dataset-card').first();
    await expect(card.locator('strong')).toContainText('1 行目');
    await expect(card.locator('.dataset-badge')).toHaveText(labels);
    await expect(card).toContainText(labels[0] === 'text' ? sample : unsafe);
    await expect(el('preview').locator('img')).toHaveCount(0);
    assert(await card.evaluate(node => {
      const style = getComputedStyle(node);
      return style.borderStyle === 'solid' && style.backgroundColor !== getComputedStyle(node.closest('dialog')).backgroundColor;
    }));
    await checkPinned('save');
  };
  const fits = async () => {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert(await el('dialog').evaluate(dialog => {
      const buttons = [...dialog.querySelectorAll('button')].filter(button => button.offsetHeight);
      return dialog.scrollWidth <= dialog.clientWidth && buttons.every((button, i) =>
        button.offsetHeight >= 44 && (!i || button.getBoundingClientRect().top - buttons[i-1].getBoundingClientRect().bottom >= 8));
    }));
  };
  await page.goto('http://studio.test/#guide');
  const guide = page.locator('#guide-1 .dataset-open');
  await guide.focus();
  await page.keyboard.press('Enter');
  await expect(el('kind')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(guide).toBeFocused();
  await guide.click();
  const filename = 'a'.repeat(180) + '.txt';
  const buffer = Buffer.from('日本語\r\n');
  await el('file').setInputFiles({ name: filename, mimeType: 'text/plain', buffer });
  await expect(el('filename')).toHaveText(filename);
  await fits();
  await el('validate').click();
  await expect(el('confirm')).toBeVisible();
  await expect(el('fixed')).toBeHidden();
  await checkPreview(['text']);
  await expect(el('save')).toBeDisabled();
  await el('overwrite').check();
  await el('save').click();
  await expect(el('use')).toHaveText('工程 2 へ進む');
  assert.deepEqual(imports[0], { kind: 'pretrain', format: 'txt', content_b64: buffer.toString('base64'), name: 'corpus', overwrite: true });
  await el('use').click();
  await expect(page.locator('#guide-2')).toBeVisible();
  await page.click('#tab-training');
  for (const [kind, theme] of [['sft', 'dark'], ['dpo', 'light'], ['grpo', 'dark']]) {
    if (await page.locator('html').getAttribute('data-theme') !== theme) await page.click('#theme-toggle');
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    if (kind === 'sft') {
      await page.click('#tab-guide');
      await page.locator('#guide-steps button').first().click();
      await guide.click();
    } else await page.click('.job-form .dataset-open');
    await el('kind').selectOption(kind);
    await expect(el('format')).toHaveValue('jsonl');
    await expect(el('format')).toBeDisabled();
    await expect(el('format')).toHaveCSS('opacity', '1');
    await expect(el('fixed')).toBeVisible();
    assert(await el('content').evaluate(node => parseFloat(getComputedStyle(node).paddingTop) >= 10));
    await el('name').fill(kind);
    await el('content').fill('bad');
    await el('validate').click();
    await expect(el('error')).toContainText('2 行目 messages');
    await expect(el('error')).toBeFocused();
    await expect(el('save')).toBeDisabled();
    await el('content').fill('first');
    await el('validate').click();
    await expect(el('save')).toBeEnabled();
    await el('content').fill('edited');
    await expect(el('preview')).toBeEmpty();
    await expect(el('status')).toContainText('再検証');
    await expect(el('save')).toBeDisabled();
    await el('validate').press('Enter');
    await expect(el('preview').locator('code')).toHaveText(sample);
    await expect(el('preview').locator('img')).toHaveCount(0);
    await checkPreview(kind === 'sft' ? ['system', 'user', 'assistant'] : Object.keys(records[kind]));
    if (kind === 'dpo') {
      await page.setViewportSize({ width: 1280, height: 800 });
      await checkPinned('save');
      await page.setViewportSize({ width: 812, height: 375 });
      await fits();
      await page.setViewportSize({ width: 375, height: 812 });
    }
    await fits();
    await el('save').click();
    const target = 'data/' + kind + '.jsonl';
    await expect(el('use')).toBeVisible();
    await checkPinned('use');
    await expect(el('list')).toContainText(target);
    await expect(el('options').locator('option[value="' + target + '"]')).toHaveCount(1);
    assert.deepEqual(imports.at(-1), { kind, format: 'jsonl', content: 'edited', name: kind, overwrite: false });
    await el('use').click();
    await expect(page.locator('#tab-training')).toHaveAttribute('aria-selected', 'true');
    await expect(page.locator('input[name=kind]:checked')).toHaveValue(kind);
    await expect(page.locator('#f-dataset')).toHaveValue(target);
  }
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch();
  try {
    await checkDatasets(browser);
    await checkRunManagement(browser);
    await checkRunComparison(browser);
    await checkEvaluation(browser);
    await checkExportChat(browser);
    await check(browser);
    await checkGuide(browser);
    await checkGuideRegressions(browser);
    await checkGuidePresets(browser);
    await checkExport(browser);
    await checkKit(browser);
    await checkMethodReadiness(browser);
  } finally { await browser.close(); }
})().catch((err) => { console.error(err); process.exitCode = 1; });
