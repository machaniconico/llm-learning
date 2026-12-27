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
function node() {
  return {
    dataset: {}, children: [],
    append(...items) { this.children.push(...items); },
    setAttribute(key, value) { this[key] = value; },
    replaceChildren(...items) { this.children = items; },
    get textContent() { return this.children.map((item) => item.textContent ?? item).join('|'); },
    set textContent(value) { this.children = [value]; },
    querySelector() { return null; },
    addEventListener() {},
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

checkPlayground().then(checkRunComparisonRefresh).catch((err) => { console.error(err); process.exitCode = 1; });
