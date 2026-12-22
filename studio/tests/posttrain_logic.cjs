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
const run = (code) => vm.runInContext(code, context);
run(asset('app.js').replace(/\ninit\(\);\s*$/, ''));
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
checkPlayground().catch((err) => { console.error(err); process.exitCode = 1; });
