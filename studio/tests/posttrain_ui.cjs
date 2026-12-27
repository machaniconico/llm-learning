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
  await page.getByText(/未作成/).first().waitFor();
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
  await page.getByText(/未作成/).first().waitFor();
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
    assert.equal(await output.innerHTML(), '');
    assert.equal(await page.innerHTML('#benchmark-error'), '');
    for (const control of [compare, target, prompt, limit, page.locator('#benchmark-chat')]) {
      assert(await control.isEnabled());
    }
    history.push(removed);
  }
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch();
  try { await check(browser); await checkGuide(browser); await checkExport(browser); await checkKit(browser); } finally { await browser.close(); }
})().catch((err) => { console.error(err); process.exitCode = 1; });
