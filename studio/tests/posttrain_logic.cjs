// Exercise the shipped JS with browser APIs replaced by local in-memory fixtures.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const asset = (name) => fs.readFileSync(path.join(__dirname, '../src/small_llm/web', name), 'utf8');
const html = asset('index.html');
const elements = {};
const groups = [...html.matchAll(/data-for="([^"]+)"/g)].map((match) => ({ dataset: { for: match[1] } }));
const nodes = new Map();
function node(tag) {
  const events = new Map();
  return {
    tag, dataset: {}, children: [],
    focus() {},
    before(item) { this.parentNode.children.splice(this.parentNode.children.indexOf(this), 0, item); },
    get firstChild() { return this.children[0]; },
    get lastChild() { return this.children.at(-1); },
    append(...items) {
      if (tag === 'textarea' && !this.children.length) this.value = items[0];
      this.children.push(...items);
      for (const item of items) if (item && typeof item === 'object') item.parentNode = this;
    },
    remove() { this.parentNode.children = this.parentNode.children.filter((item) => item !== this); },
    setAttribute(key, value) { this[key] = value; },
    replaceChildren(...items) { this.children = []; this.append(...items); },
    get textContent() { return this.children.map((item) => item.textContent ?? item).join('|'); },
    set textContent(value) { this.children = [value]; },
    querySelector() { return null; },
    addEventListener(type, listener) { events.set(type, listener); },
    fire(type) { return events.get(type)?.({ preventDefault() {}, currentTarget: this, target: this }); },
    set innerHTML(value) { throw new Error('Unexpected HTML insertion: ' + value); },
  };
}
function select(selector) {
  if (!nodes.has(selector)) nodes.set(selector, node());
  return nodes.get(selector);
}
for (const [tag, name] of html.matchAll(/<(?:input|select)\b[^>]*name="(\w+)"[^>]*>/g)) {
  if (tag.includes('id="merge-id"')) continue;
  const field = select('#f-' + name);
  field.value = tag.match(/value="([^"]+)"/)?.[1] ?? '';
  elements[name] = field;
}
elements.source_which.value = 'latest';
elements.lora.checked = elements.resume.checked = true;
select('#job-form').elements = elements;
select('input[name="preset"]:checked').value = 'nano';
const frames = [];
const context = vm.createContext({
  TextEncoder, TextDecoder, Response, AbortController, performance, cancelAnimationFrame() {},
  document: { querySelector: select, querySelectorAll: (id) => id.includes('data-for') ? groups : [], createElement: node, createElementNS: node },
  ResizeObserver: class { observe() {} },
  requestAnimationFrame: (callback) => frames.push(callback),
});
const run = (code, options) => vm.runInContext(code, context, options);
run(asset('app.js').replace(/\ninit\(\);\s*$/, ''));

const plain = (value) => JSON.parse(JSON.stringify(value));
const evalDate = '2026-12-28T04:05:06.000Z';
const skipped = { status: 'skipped', reason: { message: 'データなし' } };
const evalResult = {
  model: { run_id: 'sample', which: 'latest', step: 7, context_len: 64, tokenizer: 'abc' },
  device: 'cpu', val_batches: 2, recorded_at: evalDate,
  metrics: {
    perplexity: { status: 'ok', perplexity: 3.125, val_loss: 1.14, batches: 2, tokens: 128 },
    dpo: skipped,
    grpo: { status: 'ok', accuracy: 0.5, correct: 1, total: 2, examples: [] },
  },
};
const historyWithNames = (names) => names.map((run_id) => ({ ...evalResult, model: { ...evalResult.model, run_id } }));
context.historyFixture = historyWithNames(['=cmd', '+1', '-1', '@sum', '\tform', '\rform', 'a,b\n"c"', 'a|<b>\\d']);
const markdown = run('formatEvalMarkdown(historyFixture)');
assert(markdown.startsWith('| # | 日時 | モデル | Perplexity | DPO 勝率 | GRPO 正答率 |\n| --- | --- | --- | --- | --- | --- |'));
assert(markdown.includes('| 1 | ' + evalDate + ' | =cmd / latest (step 7) | 3.125 | スキップ（データなし） | 50.0% |'));
assert(markdown.includes('a,b<br>"c"') && markdown.includes('a\\|&lt;b&gt;\\\\d'));
const csv = run('formatEvalCsv(historyFixture)');
assert(csv.startsWith('\uFEFF#,日時,モデル,Perplexity,DPO 勝率,GRPO 正答率\r\n'));
for (const value of ['=cmd', '+1', '-1', '@sum', '\tform']) assert(csv.includes(",'" + value + ' / latest (step 7),'));
assert(csv.includes(',"\'\rform / latest (step 7)",'));
assert(csv.includes(',"a,b\n""c"" / latest (step 7)",3.125,スキップ（データなし）,50.0%\r\n'));

context.historyFixture = historyWithNames(['\n=1+1', ' =1+1', '  =SUM(A1)', ' +1', ' -1', ' @sum', '\nplain']);
const guardedCsv = run('formatEvalCsv(historyFixture)');
for (const { model: { run_id } } of context.historyFixture) {
  const cell = "'" + run_id + ' / latest (step 7)';
  assert(guardedCsv.includes(',' + (run_id.includes('\n') ? '"' + cell + '"' : cell) + ','));
}

const storageKey = 'small_llm_eval_history_v1';
const saved = new Map();
let quota = Infinity;
let byteLimit = Infinity;
context.localStorage = {
  get length() { return saved.size; },
  key: (index) => [...saved.keys()][index] ?? null,
  removeItem: (key) => saved.delete(key),
  getItem: (key) => saved.get(key) ?? null,
  setItem(key, value) {
    if ((!saved.has(key) && saved.size >= quota) || Buffer.byteLength(value) > byteLimit) {
      throw Object.assign(new Error('full'), { name: 'QuotaExceededError' });
    }
    saved.set(key, value);
  },
};
context.navigator = {};
context.crypto = require('node:crypto').webcrypto;
context.historyFixture = historyWithNames(['A', 'B', 'C']);
const tabB = vm.createContext({ ...context });
const runB = (code) => vm.runInContext(code, tabB);
runB(asset('app.js').replace(/\ninit\(\);\s*$/, ''));
for (const tab of [run, runB]) {
  assert.equal(tab('navigator.locks'), undefined);
  tab('Date.now = () => 5000; evalHistory = loadEvalHistory()');
}
function resetEvalStorage() {
  saved.clear();
  for (const tab of [run, runB]) tab('lastKnownClearedAt = 0');
}

const clearPrefix = 'small_llm_eval_clear_v1:';
// A snapshots the only key, then B publishes 6000 before A processes it.
runB('clearEvalHistory()');
assert.equal(run('evalClearedAt()'), 5000);
const storageKeyAt = context.localStorage.key;
context.localStorage.key = (index) => {
  const key = storageKeyAt(index);
  context.localStorage.key = storageKeyAt;
  runB('Date.now = () => 6000; clearEvalHistory()');
  return key;
};
assert.equal(run('evalClearedAt()'), 5000);
assert.equal(saved.size, 2);
const getItem = context.localStorage.getItem;
context.localStorage.getItem = () => { throw new Error('unavailable'); };
assert.equal(run('evalClearedAt()'), 6000);
context.localStorage.getItem = getItem;
// A partial scan must preserve both the reader's and the writer's known generation.
context.localStorage.key = () => null;
for (const tab of [run, runB]) assert.equal(tab('evalClearedAt()'), 6000);
context.localStorage.key = storageKeyAt;
resetEvalStorage();
runB('Date.now = () => 5000');

run('appendEvalHistory(historyFixture[0])');
runB('appendEvalHistory(historyFixture[1])');
runB('appendEvalHistory(historyFixture[1])'); // replay of the same completed evaluation
assert.deepEqual(plain(run('loadEvalHistory()')), context.historyFixture.slice(0, 2));
assert.equal(saved.size, 2);
assert([...saved.keys()].every((key) => key.startsWith('small_llm_eval_item_v1:')));
run('evalHistory = loadEvalHistory()');
runB('clearEvalHistory()');
assert.equal(run('evalClearedAt()'), 5000);
// The storage event has not reached this tab yet.
assert.deepEqual(plain(run('evalHistory')), context.historyFixture.slice(0, 2));
quota = saved.size;
run('appendEvalHistory(historyFixture[2])');
assert.match(run('evalStorageStatus'), /保存できません/);
assert.deepEqual(plain(run('evalHistory')), [context.historyFixture[2]]);
assert.deepEqual(plain(runB('loadEvalHistory()')), []);
quota = Infinity;
run('appendEvalHistory(historyFixture[2])');
assert.deepEqual(plain(run('evalHistory')), [context.historyFixture[2]]);
assert.deepEqual(plain(runB('loadEvalHistory()')), [context.historyFixture[2]]);
runB('clearEvalHistory()');
assert.equal(run('evalClearedAt()'), 5001);
resetEvalStorage();
saved.set(storageKey, JSON.stringify([context.historyFixture[0]]));
run('appendEvalHistory(historyFixture[1])');
assert.deepEqual(plain(run('loadEvalHistory()')), context.historyFixture.slice(0, 2));
run('clearEvalHistory()');
assert(!saved.has(storageKey));
resetEvalStorage();

context.historyFixture = historyWithNames(Array.from({ length: 55 }, (_, i) => 'model-' + i));
run('historyFixture.forEach(appendEvalHistory)');
assert.equal(saved.size, 50);
assert.deepEqual(plain(run('loadEvalHistory()')), context.historyFixture.slice(-50));
resetEvalStorage();
saved.set(storageKey, JSON.stringify(context.historyFixture));
assert.deepEqual(plain(run('loadEvalHistory()')), context.historyFixture.slice(-50));
resetEvalStorage();
run('historyFixture.slice(0, 2).forEach(appendEvalHistory)');
assert.equal(saved.size, 2);
const beforeFailure = new Map(saved);
const removeItem = context.localStorage.removeItem;
const deletions = [];
context.localStorage.removeItem = (key) => {
  deletions.push(key);
  removeItem(key);
};
context.oversized = historyWithNames(['x'.repeat(11 * 1024)])[0];
for (const [limit, bytes, entry] of [[0, Infinity, 'historyFixture[2]'], [Infinity, 10 * 1024, 'oversized']]) {
  quota = limit;
  byteLimit = bytes;
  run(`appendEvalHistory(${entry})`);
  assert.match(run('evalStorageStatus'), /保存できません/);
  assert.deepEqual(deletions, []);
  assert.deepEqual(saved, beforeFailure);
  assert.deepEqual(plain(runB('loadEvalHistory()')), context.historyFixture.slice(0, 2));
  assert.deepEqual(plain(run('evalHistory')), [...context.historyFixture.slice(0, 2), run(entry)]);
}
context.localStorage.removeItem = removeItem;
byteLimit = quota = Infinity;

// Pause A after computing 5000. B publishes 6000 before A's write lands.
const setItem = context.localStorage.setItem;
context.localStorage.setItem = (key, value) => {
  context.localStorage.setItem = setItem;
  runB('Date.now = () => 6000; clearEvalHistory()');
  setItem(key, value);
};
run('clearEvalHistory()');
assert([...saved.keys()].some((key) => key.startsWith(clearPrefix + '5000:')));
assert([...saved.keys()].some((key) => key.startsWith(clearPrefix + '6000:')));
for (const tab of [run, runB]) assert.equal(tab('evalClearedAt()'), 6000);
run('clearEvalHistory()');
assert.equal(runB('evalClearedAt()'), 6001);
assert.equal(saved.size, 3);
const legacyClear = 'small_llm_eval_cleared_at_v1';
saved.set(legacyClear, '7000');
assert.equal(run('evalClearedAt()'), 7000);
saved.set(legacyClear, '4000');
saved.set(clearPrefix + 'junk', 'Infinity');
saved.set(clearPrefix + 'fraction', '9000.5');
assert.equal(run('evalClearedAt()'), 7000);
assert.equal(runB('evalClearedAt()'), 6001);
resetEvalStorage();
saved.set(storageKey, JSON.stringify([null, {}, { ...evalResult, recorded_at: 'bad' },
  { ...evalResult, metrics: { ...evalResult.metrics, dpo: { status: 'skipped' } } }, evalResult]));
assert.deepEqual(plain(run('loadEvalHistory()')), [evalResult]);
for (const invalid of ['[broken', '{}', 'null']) {
  saved.set(storageKey, invalid);
  assert.deepEqual(plain(run('loadEvalHistory()')), []);
}
context.localStorage = {
  getItem() { throw new Error('unavailable'); },
  setItem() { throw new Error('unavailable'); },
};
assert.deepEqual(plain(run('loadEvalHistory()')), []);
run('appendEvalHistory(historyFixture[0])');
assert.match(run('evalStorageStatus'), /保存できません/);
delete context.localStorage;

context.comparisonFixture = [
  { id: 'train-a', rows: [{ step: 3, loss: 0 }, { step: 1, loss: 3, val_loss: 4 }, { step: 3, loss: null }, null] },
  { id: 'train-b', rows: [{ step: 2, loss: 2, val_loss: NaN }, { step: 3, val_loss: 1 }, { step: '4', loss: 9 }] },
  { id: 'empty' },
];
const train = plain(run('combineRunMetrics(comparisonFixture, "loss")'));
assert.deepEqual(train.rows, [{ step: 1, 0: 3 }, { step: 2, 1: 2 }, { step: 3, 0: 0 }]);
assert.deepEqual(train.series.map(({ latest, stepCount }) => [latest, stepCount]), [[0, 2], [2, 1], [undefined, 0]]);
const val = plain(run('combineRunMetrics(comparisonFixture, "val_loss")'));
assert.deepEqual(val.rows, [{ step: 1, 0: 4 }, { step: 2 }, { step: 3, 1: 1 }]);
assert.deepEqual(val.series.map(({ latest, stepCount }) => [latest, stepCount]), [[4, 1], [1, 1], [undefined, 0]]);
const near = 1.0000000000000002;
const ticks = run(`niceTicks(1, ${near})`, { timeout: 250 });
assert(ticks.length >= 2 && ticks.length <= 20);
assert(ticks.every((tick, i) => Number.isFinite(tick) && (i === 0 || tick > ticks[i - 1])));
assert(ticks[0] <= 1 && ticks.at(-1) >= near);

context.plot = Object.assign(node(), { clientWidth: 400, clientHeight: 238 });
run(`const testChart = createChart(plot, { name: 'loss', format: fmtLoss, onOverlap(value) { globalThis.overlap = value; showCompareOverlap(value); },
  series: [0, 1, 2, 3].map(key => ({ key, tone: 'run-' + key })) });`);
function drawComparison(values) {
  context.testValues = values;
  run('testChart.update([1, 2].map(step => ({ step, ...testValues })))');
  const children = context.plot.children[0].children;
  for (const child of children) {
    assert.doesNotMatch(Object.values(child).join(' '), /NaN|Infinity/);
  }
  return children;
}
const max = Number.MAX_VALUE;
for (const [low, high] of [[max, max], [-max, -max], [-max, max]]) {
  const extremeTicks = run(`niceTicks(${low}, ${high})`);
  assert(extremeTicks.length >= 2 && extremeTicks.every(Number.isFinite));
  assert(extremeTicks[0] <= low && extremeTicks.at(-1) >= high);
  const children = drawComparison([low, high, low, high]);
  if (low === high) {
    const dots = children.filter((el) => el.class?.startsWith('dot '));
    assert.equal(dots.length, 8);
    assert.equal(dots[0].cy, dots[2].y + dots[2].height / 2);
    assert(dots[0].r > dots[2].height / 2);
    assert.equal(new Set(children.filter(el => el.d).map(el => el.d)).size, 1);
  }
}
const exact = drawComparison([1, 1, 1.05, 2]).filter((el) => el.d).map((el) => el.d);
assert.deepEqual(exact, ['M62 212L388 212', 'M62 212L388 212', 'M62 202L388 202', 'M62 12L388 12']);

assert.equal(context.overlap, true);
drawComparison([1, 1.05, null, 2]);
assert.equal(context.overlap, true);
drawComparison([1, 1.06, 1.11, 2]);
assert.equal(context.overlap, true);
drawComparison([1, 1.06, null, 2]);
assert.equal(context.overlap, false);

const job = (kind) => {
  select('input[name="kind"]:checked').value = kind;
  const result = run('syncJobKind(); readJobForm()');
  assert.equal(Object.keys(result.errors).length, 0, JSON.stringify(result.errors));
  for (const group of groups) assert.equal(group.hidden, !group.dataset.for.split(' ').includes(kind));
  return result.body;
};
assert.equal(job('sft').lora.rank, 8);
elements.lora.checked = false;
elements.rank.value = '0';
assert(!('lora' in job('sft')));
elements.reference.value = 'ref';
const dpo = job('dpo');
assert.equal(dpo.reference, 'ref');
assert.equal(dpo.beta, 0.1);
assert(!('lora' in dpo || 'rank' in dpo || 'group_size' in dpo));
const grpo = job('grpo');
assert.equal(grpo.group_size, 4);
assert(!('beta' in grpo || 'preset' in grpo));
elements.rank.value = '3';
const hf = job('hf-sft');
assert.equal(hf.rank, 3);
for (const key of ['resume', 'reference', 'source', 'lora', 'group_size']) assert(!(key in hf));
const pre = job('pretrain');
assert.equal(pre.preset, 'nano');
for (const key of ['rank', 'model', 'dataset', 'source', 'reference']) assert(!(key in pre));

select('#table-details').open = true;
run('createCharts()');
const row = {step: 1, loss: 1, lr: 0, tokens_per_second: 2, vram: 0, margin: 0, accuracy: null};
context.row = row;
run('ingest(row); ingest({...row})');
assert.equal(frames.length, 1);
frames.shift()();
assert.match(select('#readouts').textContent, /Margin\|0\.000/);
assert(!select('#readouts').textContent.includes('Accuracy'));
run('ingest({...row});');
assert.equal(frames.length, 0);
run('ingest({...row, margin: 0.7, kl: 0}); ingest({...row, step: 2, margin: null})');
frames.shift()();
assert.equal(run('state.rows.length'), 2);
assert.equal(run('extraMetrics.find(m => m.key === "kl").figure.hidden'), false);
assert.match(select('#metric-table').textContent, /未計測\|未計測/);
assert.match(select('#readouts').textContent, /Margin\|0\.700/);

async function checkPlayground() {
  let sent;
  const output = [];
  context.document.createTextNode = () => ({ appendData(text) { output.push(text); } });
  context.fetch = async (url, options) => {
    sent = { url, body: JSON.parse(options.body) };
    return new Response('event: token\ndata: {"id":1,"text":"東京","top":[]}\n\nevent: done\ndata: {}\n\n');
  };
  run("state.checkpoints = [{run_id:'local', which:'best', config:{context_len:32}}, {run_id:'hf', which:'HF'}]");
  select('#ckpt-select').value = 'hf/HF';
  select('#prompt').value = '日本の首都は？';
  run('syncContextLimit()');
  assert(select('.topk').hidden);
  await run('generate({preventDefault(){}})');
  assert.equal(sent.url, '/api/hf/generate/stream');
  assert.equal(sent.body.run_id, 'hf');
  assert(!('chat' in sent.body || 'which' in sent.body));
  assert.deepEqual(output, ['東京']);
  select('#ckpt-select').value = 'local/best';
  run('syncContextLimit()');
  assert(!select('.topk').hidden);
  await run('generate({preventDefault(){}})');
  assert.equal(sent.url, '/api/generate/stream');
  assert.equal(sent.body.which, 'best');
}
async function checkRunComparisonRefresh() {
  let a = { run_id: 'run-a', has_metrics: true, step: 1, mtime_ms: 1 };
  const b = { run_id: 'run-b', has_metrics: true, step: 2, mtime_ms: 1 };
  const requests = new Map([['run-a', []], ['run-b', []]]);
  const flush = () => new Promise((resolve) => setImmediate(resolve));
  context.document.activeElement = { closest: () => null };
  context.fetch = async (url, { signal }) => {
    if (url === '/api/runs/summary') return { ok: true, json: async () => [a, b] };
    const id = url.split('/')[3];
    return new Promise((resolve) => requests.get(id).push({
      signal, complete: (rows) => resolve({ ok: true, json: async () => rows }),
    }));
  };
  run('compareChart = { update(rows, options) { globalThis.comparisonRows = rows; testChart.update(rows, options); } }');
  await run('refreshSummary()');
  run('compareIds.add("run-a"); compareIds.add("run-b"); refreshRunComparison()');
  const aRequests = requests.get('run-a');
  const bRequests = requests.get('run-b');
  for (let step = 2; step <= 4; step++) {
    a = { ...a, step, mtime_ms: step };
    await run('refreshSummary()');
  }
  assert.equal(aRequests.length, 4);
  assert(aRequests.slice(0, -1).every(({ signal }) => signal.aborted));
  assert.equal(bRequests.length, 1);
  assert.equal(bRequests[0].signal.aborted, false);

  bRequests[0].complete([{ step: 2, loss: 0.75 }]);
  await flush();
  assert.deepEqual(plain(run('compareCache.get("run-b").rows')), [{ step: 2, loss: 0.75 }]);
  assert.deepEqual(plain(context.comparisonRows), [{ step: 2, 1: 0.75 }]);
  assert.match(select('#run-compare-status').textContent, /読み込み中/);

  a = { ...a, mtime_ms: 5 };
  await run('refreshSummary()');
  assert.equal(aRequests.length, 5);
  assert.equal(bRequests.length, 1);
  aRequests.at(-2).complete([{ step: 4, loss: 999 }]);
  await flush();
  assert.equal(run('compareCache.has("run-a")'), false);
  assert.deepEqual(plain(context.comparisonRows), [{ step: 2, 1: 0.75 }]);
  run('compareCache.set("run-a", { rows: [{ step: 2, loss: 0.75 }] }); renderRunComparison()');
  assert.match(select('#run-compare-status').textContent, /重なっている点/);
  run('compareIds.delete("run-a"); refreshRunComparison()');
  assert.doesNotMatch(select('#run-compare-status').textContent, /重なっている点/);
  assert.equal(aRequests.at(-1).signal.aborted, true);
  assert.equal(bRequests[0].signal.aborted, false);
}

async function checkReport() {
  const config = { lr: 0.001, seed: 0, compile: false, preset: null, dataset: '<img>|&', lora: { targets: ['a', 'b'] } };
  let rows = [
    { run_id: 'cpu', kind: 'sft', config, has_metrics: true, step: 4 },
    { run_id: 'gpu', kind: 'sft', config: { ...config, lr: 0.002, lora: { targets: ['b', 'a'] } }, has_metrics: true, step: 2 },
    { run_id: 'legacy', has_metrics: true, step: 1 },
    { run_id: 'settings', kind: 'hf-sft', config_source: 'adapter/studio.json', config: { model: 'local' } },
  ];
  const calls = [];
  context.fetch = async (url) => {
    if (url.endsWith('/summary')) return Response.json(rows);
    const id = url.split('/')[3];
    calls.push(id);
    return Response.json({
      cpu: [{ step: 4, lr: 0.4 }, { step: 4, loss: 1, lr: 0, vram: 0, tokens_per_second: 24 },
        { step: 2, lr: 0.02, val_loss: 2 }, { step: 4, lr: -1, vram: false, tokens_per_second: '5' },
        { step: 5, lr: null, vram: -1 }, { step: 2.5, lr: 1 }],
      gpu: [{ step: 2, vram: 2 ** 30, lr: 0.001 }], legacy: [{ step: 1, loss: 0 }],
    }[id]);
  };
  run('compareIds.clear(); refreshRunComparison()');
  await run('refreshSummary()');
  run('summaries.forEach(row => compareIds.add(row.run_id)); refreshRunComparison()');
  await new Promise((resolve) => setImmediate(resolve));
  for (const [metric, text] of Object.entries({ loss: '1.000', val_loss: '2.000', lr: '1.0e-3', tokens_per_second: '24.0 tok/s', vram: '1.00 GiB' })) {
    run(`compareMetric = "${metric}"; renderRunComparison()`);
    assert(select('#run-compare-legend').textContent.includes(text));
    assert(context.plot.children[0]['aria-label'].includes(text));
    assert(select('#run-compare-legend').textContent.includes('未計測'));
  }
  assert.deepEqual(calls, ['cpu', 'gpu', 'legacy']);
  assert.match(select('#run-compare-legend').textContent, /0 B/);
  const table = select('#config-table');
  assert.match(table.textContent, /モデル以外は既定値/);
  assert.match(table.textContent, /<img>\|&/);
  const report = plain(run('runReport()'));
  assert.equal(report.selected_metric, 'vram');
  assert.deepEqual(report.runs[0].latest_metrics, { lr: 0, tokens_per_second: 24, vram: 0 });
  assert.equal(report.runs[2].latest_metrics.vram, null);
  const row = (key) => report.config_comparison.rows.find((item) => item.key === key);
  assert(row('lr').different && row('compile').insufficient);
  assert.equal(row('compile').cells[0].value, false);
  assert.equal(row('seed').cells[0].value, 0);
  assert.deepEqual(row('preset').cells.map((cell) => cell.state), ['unset', 'unset', 'unknown', 'na']);
  assert(run('runMarkdown(runReport())').includes('&lt;img&gt;\\|&amp;'));
  run('diffOnly = true; renderConfigComparison()');
  const keys = plain(run('runReport().config_comparison.rows.map(r => r.key)'));
  assert.deepEqual(keys, ['kind', 'lr', 'lora.targets']);
  const md = run('runMarkdown(runReport())').split('### 学習設定')[1];
  assert.deepEqual(md.trim().split('\n').slice(4).map((line) => line.split(' | ')[0].slice(2)), ['方式', 'lr', 'lora.targets']);
  assert.deepEqual(table.children.find((child) => child.tag === 'table').children[1].children.map((tr) => tr.children[0].textContent), ['方式', 'lr', 'lora.targets']);
  rows[0].config.lr = 0.002;
  await run('refreshSummary()');
  assert(!table.textContent.includes('lr'));
  rows = rows.slice(-1);
  await run('refreshSummary()');
  assert.deepEqual(plain(run('[...compareIds]')), ['settings']);
  assert(select('#config-diff').disabled && table.textContent.includes('local'));
  assert.equal(calls.length, 3);

  rows = [
    { run_id: 'no-lora', kind: 'sft', config: { lora: null }, step: null },
    { run_id: 'with-lora', kind: 'sft', config: { lora: { rank: 8 } }, step: null },
  ];
  await run('refreshSummary()');
  run('summaries.forEach(row => compareIds.add(row.run_id)); diffOnly = true; renderConfigComparison()');
  const rendered = table.children.find((child) => child.tag === 'table');
  assert(rendered);
  assert.deepEqual(rendered.children[1].children.map((tr) => tr.textContent), ['lora.rank|差分|未設定|8']);
  const markdown = run('runMarkdown(runReport())');
  assert.match(markdown, /\| no-lora \| sft \| - \|/);
  assert.match(markdown, /\| lora\.rank \| 差分 \| 未設定 \| 8 \|/);
  const json = JSON.parse(run('JSON.stringify(runReport())'));
  assert.equal(json.config_comparison.diff_only, true);
  assert.deepEqual(json.config_comparison.rows, [{
    key: 'lora.rank',
    cells: [
      { state: 'unset', value: null, text: '未設定' },
      { state: 'known', value: 8, text: '8' },
    ],
    different: true,
    insufficient: false,
  }]);
  assert.equal(calls.length, 3);
}

async function checkOllamaGuide() {
  const panel = select('#ollama-guide');
  panel.contains = (item) => panel.children.includes(item);
  panel.scrollIntoView = () => {};
  const posts = [];
  let finish;
  let timeout = false;
  let statusCalls = 0;
  context.fetch = async (url, options) => {
    if (url.endsWith('/ollama')) return Response.json({
      export_name: 'story', model_tag: 'story', precision: 'q4_0', export_created_at: 123, notes: [],
      commands: { cd: 'cd', create: 'create', run: 'run', show: 'show' }, modelfile: 'FROM ./model.gguf',
    });
    if (url.endsWith('/status')) {
      statusCalls++;
      if (statusCalls > 1) return Response.json({ detail: 'offline' }, { status: 503 });
      return Response.json({ available: true, models: [{ name: 'demo:latest' }, { name: 'other' }] });
    }
    const body = JSON.parse(options.body);
    posts.push(body);
    if (url.endsWith('/create')) return timeout ? Response.json({}, { status: 504 })
      : Response.json({ ...body, registered: true });
    if (body.model === 'other') return Response.json({ response: '<img src=x>', tok_per_s: 40, total_duration_ms: 1500, eval_count: 24 });
    return new Promise((resolve) => { finish = () => resolve(Response.json({ detail: 'failed' }, { status: 502 })); });
  };
  await run('openOllamaGuide("story", document.createElement("button"))');
  const all = (item) => [item, ...(item.children ?? []).flatMap(all)];
  const button = (label) => all(panel).find((item) => item.tag === 'button' && item.textContent === label);
  const click = (label) => button(label).fire('click');
  const review = () => click('登録内容を確認');
  const confirm = () => click('このタグで登録する');
  review();
  click('キャンセル');
  review();
  panel.onkeydown({ key: 'Escape', preventDefault() {} });
  assert(!panel.hidden);
  review();
  const tag = all(panel).find((item) => item.tag === 'input');
  tag.value = 'demo';
  tag.fire('input');
  await confirm();
  assert.equal(posts.length, 0);
  review();
  assert.match(panel.textContent, /demo:latest.*置き換/);
  await Promise.all([confirm(), confirm()]);
  assert.deepEqual(posts, [{ model_tag: 'demo:latest', export_created_at: 123, confirmed: true }]);
  assert.match(panel.textContent, /登録しました/);
  const [model, other] = all(panel).filter((item) => item.tag === 'select');
  assert.equal(model.value, 'demo:latest');
  assert(!other.textContent.includes('demo:latest'));
  other.value = 'other';
  other.fire('change');
  const generate = () => click('テスト推論を実行');
  const result = generate();
  assert.equal(posts.length, 2);
  finish();
  await result;
  assert.deepEqual(posts.slice(1), ['demo:latest', 'other'].map((model) =>
    ({ model, prompt: 'こんにちは', temperature: 0, num_predict: 128 })));
  assert.match(panel.textContent, /40.0 tok\/s.*1,500 ms.*24 トークン.*<img src=x>/);
  assert(all(panel).some((item) => item.className === 'notice notice-error'));
  const stale = generate();
  const old = panel.children[2];
  const prior = old.textContent;
  click('閉じる');
  finish();
  await stale;
  assert.equal(posts.length, 4);
  assert.equal(old.textContent, prior);

  await run('openOllamaGuide("story", document.createElement("button"))');
  review();
  await confirm();
  assert.match(panel.textContent, /登録しました.*一覧を取得できません/);
  timeout = true;
  review();
  await confirm();
  assert.match(panel.textContent, /登録結果を確認できません/);
  assert.equal(statusCalls, 3);
  assert.equal(posts.length, 6);

}

async function checkEvalSuite() {
  const field = (name) => select('#eval-suite-' + name);
  const catalog = {
    presets: [{ name: 'basic-qa', label: '基本 QA', description: '基本問題', case_count: 5 }],
    limits: { max_targets: 4, max_cases: 20, max_prompt_chars: 4096, max_pattern_chars: 256, max_tokens: 128, max_jsonl_bytes: 1048576 },
  };
  const ckpts = [
    { run_id: 'small', which: 'latest', step: 1 }, { run_id: 'small', which: 'best', step: 2 },
    { run_id: 'other', which: 'latest', step: 3 }, { run_id: 'extra', which: 'latest', step: 4 },
    { run_id: 'adapter', which: 'HF' },
  ];
  const dangerous = '<img src=x onerror=alert(1)>\n<script>alert(1)</script>';
  const model = 'qwen2.5:0.5b';
  const inline = [{ id: 'math', prompt: '1+1 は？', rule: { type: 'exact', expected: '2' } }];
  const post = [];
  let nextPost;
  let getOllama = () => Response.json({ available: true, models: [{ name: ' ' + model + ' ' }, { name: model }] });
  let getCatalog = () => Response.json(catalog);
  context.fetch = (url, options) => {
    assert(options.method === (url === '/api/eval-suite' ? 'POST' : 'GET'));
    if (url === '/api/eval-suite/presets') return getCatalog();
    if (url === '/api/ollama/status') return getOllama();
    assert.equal(url, '/api/eval-suite');
    post.push(JSON.parse(options.body));
    return nextPost();
  };
  const downloads = [];
  context.Blob = Blob;
  context.URL = {
    createObjectURL(blob) { downloads.push({ blob }); return 'blob:report'; },
    revokeObjectURL() {},
  };
  context.setTimeout = () => {};
  context.document.body = node('body');
  const createElement = context.document.createElement;
  context.document.createElement = (tag) => {
    const el = createElement(tag);
    if (tag === 'a') el.click = () => { downloads.at(-1).name = el.download; };
    return el;
  };
  field('source').value = 'preset';
  field('preset').value = 'basic-qa';
  field('tokens').valueAsNumber = 32;
  field('chat').checked = true;
  run('bindEvalSuite()');
  const refreshCheckpointsFixture = (list) => {
    context.checkpointsFixture = list;
    run('state.checkpoints = checkpointsFixture; syncEvalSuiteCheckpoints({ status: "fulfilled" })');
  };
  refreshCheckpointsFixture(ckpts);
  const add = (id) => {
    field('target').value = id;
    field('target').fire('change');
    field('add').fire('click');
  };
  const remove = (index) => field('targets').children[index].children[1].fire('click');
  const source = (kind) => {
    field('source').value = kind;
    field('source').fire('change');
    for (const id of ['preset', 'jsonl', 'cases']) {
      assert.equal(field('source-' + id).hidden, id !== kind);
      if (id !== kind) assert.equal(field(id).disabled, true);
    }
  };
  const submit = () => field('form').fire('submit');
  const refresh = () => run('refreshEvalSuiteLists()');

  getCatalog = () => Response.json({ detail: 'catalog unavailable' }, { status: 500 });
  getOllama = () => Response.json({ available: false, models: [], error: 'offline fixture' });
  await refresh();
  assert.match(field('catalog-status').textContent, /一覧を更新.*catalog unavailable/);
  assert.match(field('ollama-status').textContent, /接続できません.*offline fixture/);
  getCatalog = () => Response.json({});
  await refresh();
  assert.match(field('catalog-status').textContent, /応答形式が不正/);
  await submit();
  assert.equal(post.length, 0);
  getCatalog = () => Response.json(catalog);
  await refresh();
  assert.match(field('token-label').textContent, /128/);

  const cp = { kind: 'checkpoint', run_id: 'small', which: 'best' };
  const ol = { kind: 'ollama', model };
  const cpId = 'checkpoint:small/best';
  const olId = 'ollama:' + model;
  nextPost = () => Response.json({ detail: 'GPU busy' }, { status: 409 });
  add(cpId);
  await submit();
  assert.deepEqual(post.at(-1), { targets: [cp], source: { kind: 'preset', name: 'basic-qa' }, max_tokens: 32, chat: true });
  assert.match(field('error').textContent, /GPU は使用中/);

  let settleOld;
  getOllama = () => new Promise((resolve) => { settleOld = resolve; });
  const oldRefresh = refresh();
  getOllama = () => Response.json({ available: true, models: [{ name: ' ' + model + ' ' }, { name: model }] });
  await refresh();
  settleOld(Response.json({ available: true, models: [] }));
  await oldRefresh;
  assert.match(field('ollama-status').textContent, /1 件/);

  remove(0);
  add(olId);
  add(cpId);
  add(cpId);
  assert.match(field('target-error').textContent, /追加済み/);
  assert.equal(field('target')['aria-invalid'], 'true');
  add('checkpoint:small/latest');
  add('checkpoint:other/latest');
  add('checkpoint:extra/latest');
  assert.match(field('target-error').textContent, /4 件まで/);
  assert.equal(field('targets').children.length, 4);
  const first = field('targets').children[0];
  const second = field('targets').children[1];
  await refresh();
  refreshCheckpointsFixture([{ ...ckpts[1], step: 8 }, ckpts[2], ckpts[3]]);
  assert.equal(field('targets').children.length, 3);
  assert.equal(field('targets').children[0], first);
  assert.equal(field('targets').children[1], second);
  assert.match(second.textContent, /best \(step 8\)/);
  assert.match(field('checkpoints-removed').textContent, /small \/ latest/);
  remove(2);

  field('cases').value = JSON.stringify(inline);
  field('jsonl').value = 'cases/quick-qa.jsonl';
  field('chat').checked = false;
  const common = { targets: [ol, cp], max_tokens: 32, chat: false };
  for (const [kind, payload] of [
    ['preset', { name: 'basic-qa' }], ['jsonl', { path: 'cases/quick-qa.jsonl' }], ['cases', { cases: inline }],
  ]) {
    source(kind);
    await submit();
    assert.deepEqual(post.at(-1), { ...common, source: { kind, ...payload } });
  }
  const beforeInvalid = post.length;
  for (const value of ['', '{', '{}', '[]', JSON.stringify(Array(21).fill(inline[0])), JSON.stringify([...inline, ...inline])]) {
    field('cases').value = value;
    await submit();
    assert.equal(field('cases')['aria-invalid'], 'true');
  }
  field('cases').value = JSON.stringify([{ ...inline[0], prompt: '𠮷'.repeat(4097) }]);
  await submit();
  assert.match(field('source-error').textContent, /4096 文字/);
  field('cases').value = JSON.stringify(inline);
  field('tokens').valueAsNumber = 129;
  await submit();
  assert.match(field('tokens-error').textContent, /128/);
  assert.equal(post.length, beforeInvalid);
  field('tokens').valueAsNumber = 32;

  field('json').fire('click');
  field('markdown').fire('click');
  assert.equal(downloads.length, 0);
  const result = {
    source: { kind: 'cases' }, settings: { max_tokens: 32, chat: false, checkpoint_greedy: true, ollama_temperature: 0 },
    targets: [
      { ...ol, id: olId, summary: { total: 2, passed: 2, failed: 0, errors: 0, pass_rate: 1 } },
      { ...cp, id: cpId, step: 8, device: 'cpu', summary: { total: 2, passed: 0, failed: 1, errors: 1, pass_rate: 0 } },
    ],
    cases: [
      { ...inline[0], prompt: dangerous, answers: [
        { target_id: olId, text: dangerous, status: 'pass', error: null },
        { target_id: cpId, text: '', status: 'fail', error: null },
      ] },
      { ...inline[0], id: 'next', answers: [
        { target_id: olId, text: '2', status: 'pass', error: null },
        { target_id: cpId, text: null, status: 'error', error: { code: 'prompt_context', message: 'No room' } },
      ] },
    ],
  };
  const report = { result, markdown: '# API からのレポート\n' };
  let finish;
  nextPost = () => new Promise((resolve) => { finish = resolve; });
  const pending = submit();
  await submit();
  assert.equal(post.length, beforeInvalid + 1);
  assert.equal(field('form')['aria-busy'], 'true');
  assert.equal(field('submit')['aria-disabled'], 'true');
  assert.match(field('status').textContent, /実行中/);
  finish(Response.json(report));
  await pending;
  assert.equal(field('form')['aria-busy'], 'false');
  assert.match(field('status').textContent, /完了/);
  assert.equal(field('results').hidden, false);
  assert.deepEqual(field('summary').children.map((row) => row.children.map((cell) => cell.textContent)), [
    ['Ollama · ' + model, '100.0%', '2 / 2', '0', '0'],
    ['チェックポイント · small / best (step 8)', '0.00%', '0 / 2', '1', '1'],
  ]);
  for (const row of field('summary').children) {
    assert.deepEqual(row.children.slice(1).map((cell) => cell['data-label']), ['合格率', '合格 / 全件', '不合格', 'エラー']);
  }
  const [firstCase, secondCase] = field('details').children;
  assert.match(firstCase.textContent, /^math\|プロンプト/);
  assert.match(secondCase.textContent, /^next\|プロンプト/);
  const [firstAnswer, secondAnswer] = firstCase.children[2].children;
  assert.equal(firstAnswer.children[2].tag, 'pre');
  assert.deepEqual(firstAnswer.children[2].children, [dangerous]);
  assert.match(secondAnswer.textContent, /small.*不合格.*空欄/);
  assert.match(secondCase.textContent, /合格.*エラー.*prompt_context.*No room/);
  field('json').fire('click');
  field('markdown').fire('click');
  assert.deepEqual(downloads.map(({ name }) => name), ['eval-suite.json', 'eval-suite.md']);
  assert.equal(await downloads[0].blob.text(), JSON.stringify(result, null, 2));
  assert.equal(await downloads[1].blob.text(), report.markdown);

  for (const [status, detail, message] of [
    [422, [{ loc: ['body', 'source', 'cases', 0, 'rule'], msg: 'Bad rule' }], /入力内容.*Bad rule/],
    [409, 'GPU busy', /GPU は使用中/],
    [502, 'Bad Ollama response', /Ollama の応答/],
    [503, 'Ollama unavailable', /Ollama に接続できない/],
  ]) {
    nextPost = () => Response.json({ detail }, { status });
    const attempt = submit();
    assert.equal(field('results').hidden, true);
    assert.equal(field('json').disabled, true);
    assert.equal(field('markdown').disabled, true);
    await attempt;
    assert.match(field('error').textContent, message);
    if (status === 422) assert.equal(field('cases')['aria-invalid'], 'true');
    assert.equal(field('cases').value, JSON.stringify(inline));
    assert.equal(field('jsonl').value, 'cases/quick-qa.jsonl');
    assert.equal(field('submit')['aria-disabled'], 'false');
    assert.deepEqual(post.at(-1), { ...common, source: { kind: 'cases', cases: inline } });
    field('json').fire('click');
    field('markdown').fire('click');
  }
  assert.equal(downloads.length, 2);
  nextPost = () => Response.json(report);
  await submit();
  assert.equal(field('results').hidden, false);
  assert.equal(field('error').textContent, '');
}

async function checkDatasetInspector() {
  const field = key => select('#dataset-' + key);
  const trigger = { closest: () => null };
  context.document.querySelectorAll = selector => selector === '.dataset-open' ? [trigger] : [];
  field('dialog').showModal = () => {};
  field('file').files = [];
  field('options').options = [];
  for (const key of ['error', 'status']) field(key).focus = () => {};
  const settings = [field('context'), field('generation'), field('content')];
  for (const input of settings) input.removeAttribute = key => { delete input[key]; };
  field('inputs').querySelectorAll = () => settings.filter(input => input['aria-invalid']);
  select('input[name="kind"]:checked').value = 'grpo';
  elements.source.value = 'run';
  elements.source_which.value = 'best';
  elements.max_new_tokens.value = '3';
  run("state.checkpoints = [{run_id:'run',which:'latest',config:{context_len:64}}, {run_id:'run',which:'best',config:{context_len:7}}]");
  const requests = [];
  const unsafe = '<img src=x onerror=alert(1)>';
  const base = { context_len: 7, status: 'ok', inspected_rows: 2, preview: [], warnings: [], stats: {} };
  let inspection;
  context.fetch = async (url, options) => {
    if (url === '/api/datasets') return Response.json({ datasets: [{ name: 'corpus', path: 'data/corpus.jsonl', bytes: 1 }] });
    const body = JSON.parse(options.body);
    requests.push(body);
    if (url.endsWith('/import')) return Response.json({ kind: body.kind, path: 'data/test.jsonl' });
    for (const key of ['context_len', 'max_new_tokens']) {
      if (body[key] === 0) return Response.json({ detail: { field: key, message: '範囲外' } }, { status: 422 });
    }
    const sample = JSON.stringify({ text: unsafe, prompt: unsafe, answer: '4', chosen: 'a', rejected: 'b',
      messages: [{ role: 'assistant', content: unsafe }] });
    return Response.json({ kind: body.kind, rows: 2, bytes: 99, preview: [{ line: 1, sample }], inspection });
  };
  run('bindDatasets()');
  trigger.onclick();
  const change = () => field('inputs').oninput();
  const validate = () => field('validate').onclick();
  field('name').value = 'test';
  field('content').value = 'sample';
  change();
  const input = { kind: 'grpo', format: 'jsonl', content: 'sample' };
  const pending = validate();
  assert(field('validate').disabled);
  await validate();
  await pending;
  assert.deepEqual(requests, [{ ...input, context_len: 7, max_new_tokens: 3 }]);
  assert.equal(field('inspection').textContent, '');
  assert(!field('save').disabled);
  await field('save').onclick();
  assert.deepEqual(requests.at(-1), { ...input, name: 'test', overwrite: false });
  for (const setting of settings.slice(0, 2)) {
    setting.value = '0';
    change();
    await validate();
    assert.equal(setting['aria-invalid'], 'true');
    assert(field('save').disabled);
    setting.value = '';
    change();
    assert(!setting['aria-invalid']);
  }
  for (const reason of ['tokenizer_missing', 'tokenizer_invalid', 'tokenization_failed']) {
    inspection = { ...base, status: 'unavailable', reason, inspected_rows: 0 };
    await validate();
    assert.deepEqual(requests.at(-1), input);
    assert.match(field('inspection').textContent, /工程 2/);
    assert(field('preview').textContent.includes(unsafe));
    assert(!field('save').disabled);
  }
  const assertSafe = element => {
    if (typeof element !== 'object') return;
    assert.notEqual(element.tag, 'img');
    assert(!Object.keys(element).some(key => /^on/i.test(key)));
    element.children.forEach(assertSafe);
  };
  for (const [kind, code, metric, label] of [
    ['grpo', 'grpo_context_exceeded', 'answer_tokens', '正解'],
    ['sft', 'sft_truncated', 'target_tokens', '予測位置'],
    ['dpo', 'dpo_identical_tokenized', 'chosen_minus_rejected', '長さの差'],
    ['pretrain', 'pretrain_long_document', 'document_tokens', '学習窓より長い文書'],
  ]) {
    const kindChanged = field('kind').value !== kind;
    if (kindChanged) field('context').value = '9';
    field('kind').value = kind;
    change();
    if (kindChanged) assert.equal(field('context').value, '', 'reset context length on kind change');
    assert.equal(field('preview').textContent + field('inspection').textContent, '');
    assert(field('save').disabled);
    const detail = { line: 1, warnings: [code], metrics: { [metric]: 14 } };
    if (kind === 'sft') detail.mask = [
      { start: 0, end: 4, state: 'masked', pieces: ['<|system|>', '<|user|>', '<|assistant|>', unsafe] },
      { start: 7, end: 11, state: 'supervised', pieces: [
        'æĿ±', 'Ġ', 'ãĤĪãĤįãģĹãģıãģĬé¡ĺãģĦãģĦãģŁãģĹãģ¾ãģĻ', 'a'.repeat(31) + 'ðŁĺĢb',
      ] },
      { start: 11, end: 12, state: 'truncated', pieces: ['<|eos|>'] },
    ];
    inspection = { ...base, status: 'partial', inspected_rows: 1, preview: [detail],
      stats: { [metric]: { min: 14, max: 14, mean: 14, p95: 14 } }, warnings: [{ code, count: 1, lines: [1] }] };
    if (kind === 'grpo') {
      inspection.answer_formats = { integer: 1 };
      field('generation').value = '5';
    } else assert.equal(field('generation').value, '');
    await validate();
    if (kindChanged) assert(!('context_len' in requests.at(-1)));
    assert(!field('save').disabled);
    const summary = field('inspection').textContent;
    assert(summary.includes(label) && summary.includes('P95') && summary.includes('全 2 件中 1 件を検査'));
    assert(summary.includes('行番号 1'));
    if (kind === 'grpo') assert(summary.includes('整数'));
    if (kind === 'sft') {
      const text = field('preview').textContent;
      for (const part of ['教師対象外', '教師対象|', '切り詰め', '3 トークン省略', '2 トークン省略']) assert(text.includes(part));
      const pieces = field('preview').children[0].children
        .filter(item => item.className?.startsWith('inspection-mask '))
        .flatMap(span => span.children.slice(1).map(piece => piece.textContent));
      assert.deepEqual(pieces, [
        '<|system|>', '<|user|>', '<|assistant|>', '<img·src=x·onerror=alert(1)>',
        '東', '·', 'よろしくお願いいたします', 'a'.repeat(31) + '😀…', 'EOS',
      ]);
      assert(text.includes(unsafe));
      assertSafe(field('preview'));
    }
  }
  field('name').value = '';
  change();
  await validate();
  assert(field('save').disabled);
  field('overwrite').checked = true;
  field('overwrite').onchange();
  assert(!field('save').disabled);
  field('context').value = '9';
  change();
  assert(field('save').disabled && !field('overwrite').checked);
  assert.equal(field('inspection').textContent, '');
}

checkPlayground().then(checkRunComparisonRefresh).then(checkReport).then(checkOllamaGuide).then(checkEvalSuite).then(checkDatasetInspector)
  .catch((err) => { console.error(err); process.exitCode = 1; });
