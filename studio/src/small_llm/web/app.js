// Small LLM Studio: FastAPI (server.py) の API だけを使う画面ロジック。
// 動的な文字列は必ず textContent / createTextNode 経由で挿入する。

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const SVG_NS = 'http://www.w3.org/2000/svg';
const TABS = ['training', 'chat', 'tokenizer', 'inspector', 'guide', 'radar'];
const RUN_ID = /^[a-zA-Z0-9_-]{1,80}$/;
const FALLBACK_VRAM = 32 * 1024 ** 3;

const CMD = {
  studio: 'uv run llm studio',
  data: 'uv run llm data prepare tinystories-en --max-docs 5000',
  tokenizer: 'uv run llm tokenizer train --vocab-size 8192',
  pretrain: 'uv run llm train pretrain --preset nano --max-steps 300',
  sftData: 'uv run llm data prepare sft-demo',
};

// config.py の PRESETS と同じ値。/api/env が取れないときだけ使う。
const base = { vocab_size: 8192, rope_theta: 10000, tie_weights: true };
const FALLBACK_PRESETS = {
  nano: { ...base, d_model: 384, n_layers: 6, n_heads: 6, n_kv_heads: 2, context_len: 512 },
  micro: { ...base, d_model: 512, n_layers: 8, n_heads: 8, n_kv_heads: 2, context_len: 1024 },
  small: { ...base, d_model: 768, n_layers: 12, n_heads: 12, n_kv_heads: 4, context_len: 1024 },
  medium: { ...base, d_model: 1024, n_layers: 24, n_heads: 16, n_kv_heads: 4, context_len: 2048 },
};

const state = {
  env: null,
  runs: [],
  runId: null,
  runSeq: 0,
  rows: [],
  stream: null,
  checkpoints: [],
  job: null,
  pollTimer: 0,
  gen: null,
  generationSeq: 0,
  historyKey: null,
  chatHistory: [],
  draftRevision: 0,
  modelsChanged: false,
  insp: null,
  node: 'attn', // Model Inspector で選択中の層。プリセットを切り替えても保つ。
  nodeKey: 'attn', // 同じ層が図に 2 つある場合に、押した方を覚える。
};

/* ================= DOM と書式 ================= */

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') el.className = value;
    else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? '' : value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs ?? {})) el.setAttribute(key, value);
  el.append(...children);
  return el;
}

function icon(name) {
  return s('svg', { class: 'icon', 'aria-hidden': 'true' }, s('use', { href: `#i-${name}` }));
}

const intFormat = new Intl.NumberFormat('ja-JP');
const fmtInt = (n) => intFormat.format(n);
const fmtCount = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : fmtInt(n));
const fmtLoss = (n) => (Number.isFinite(n) ? n.toFixed(Math.abs(n) >= 100 ? 1 : 3) : '未計測');
const fmtLr = (n) => (!Number.isFinite(n) ? '未計測' : n === 0 ? '0' : n.toExponential(1));
const fmtRate = (n) => (!Number.isFinite(n) ? '未計測' : n >= 1000 ? fmtCount(n) : n.toFixed(n >= 100 || n === 0 ? 0 : 1));

const fmtFixed = (n, digits) => n.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
/** 非ゼロの極小割合は 0.00% に丸めない。 */
const fmtPercent = (ratio) => {
  const pct = ratio * 100;
  return pct > 0 && pct < 0.01 ? '<0.01%' : `${fmtFixed(pct, ratio < 0.1 ? 2 : 1)}%`;
};

function fmtBytes(n) {
  if (n >= 1024 ** 3) return `${fmtFixed(n / 1024 ** 3, n >= 10 * 1024 ** 3 ? 1 : 2)} GiB`;
  if (n >= 1024 ** 2) return `${fmtFixed(n / 1024 ** 2, 1)} MiB`;
  if (n >= 1024) return `${fmtFixed(n / 1024, 1)} KiB`;
  return `${n} B`;
}

const store = {
  get(key) {
    try { return localStorage.getItem(key); } catch { return null; }
  },
  set(key, value) {
    try {
      if (value === null) localStorage.removeItem(key);
      else localStorage.setItem(key, value);
    } catch { /* storage disabled: state lives only in this page */ }
  },
};

function announce(message) {
  $('#announce').textContent = message;
}

/* ================= API ================= */

class ApiError extends Error {
  constructor(status, message, fields = {}) {
    super(message);
    this.status = status;
    this.fields = fields;
  }
}

async function toError(response) {
  let detail;
  try { detail = (await response.json()).detail; } catch { /* non-JSON body such as a 500 page */ }
  const fields = {};
  let message = typeof detail === 'string' ? detail : `HTTP ${response.status}`;
  if (typeof detail?.message === 'string') {
    message = (detail.line ? detail.line + ' 行目 ' : '') + (detail.field ? detail.field + ' · ' : '') + detail.message;
    if (detail.field) fields[detail.field] = detail.message;
  }
  if (Array.isArray(detail)) {
    message = detail.map((item) => {
      const name = item.loc?.slice(1).join('.');
      if (name) fields[name] = item.msg;
      return name ? `${name}: ${item.msg}` : item.msg;
    }).join(' / ');
  }
  return new ApiError(response.status, message, fields);
}

async function request(path, { method, body, signal } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method: method ?? (body === undefined ? 'GET' : 'POST'),
      headers: body === undefined ? undefined : { 'content-type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    setOffline(true);
    throw new ApiError(0, 'API に接続できません');
  }
  setOffline(false);
  if (!response.ok) throw await toError(response);
  return response;
}

const api = async (path, options) => (await request(path, options)).json();

/* ================= 通知・回復手順 ================= */

function commandList(commands) {
  return h('div', { class: 'commands' }, commands.map((command) => {
    const code = h('code', { tabindex: '0' }, command); // 横スクロールをキーボードでも操作できるようにする
    const button = h('button', { type: 'button', class: 'btn btn-quiet btn-icon', 'aria-label': `コマンドをコピー: ${command}` }, icon('copy'));
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(command);
        button.replaceChildren(icon('check'));
        announce('コマンドをコピーしました');
        setTimeout(() => button.replaceChildren(icon('copy')), 1600);
      } catch {
        getSelection().selectAllChildren(code);
        announce('コピーできないため、コマンドを選択しました');
      }
    });
    return h('div', { class: 'command' }, code, button);
  }));
}

/** サーバーの status と detail から、次に取る操作を決める。 */
function advise(status, message) {
  const tell = (title, text, commands) => ({ title, text, commands });
  if (status === 0) return tell('API に接続できません', 'studio/ ディレクトリでサーバーを起動してから、ページを再読み込みしてください。', [CMD.studio]);
  if (status === 503 && message.startsWith('Ollama')) return tell('Ollama に接続できないか、応答がタイムアウトしました', '起動状態を確認し、もう一度お試しください。', ['ollama serve']);
  if (status === 503) return tell('HF の追加パッケージが必要です', '次のコマンドで Studio を再起動してください。', ['uv run --extra hf llm studio']);
  if (status === 409) return tell('GPU は使用中です (409)', '学習か生成が実行中です。終了を待つか、実行中の処理を停止してからもう一度試してください。');
  if (/mismatch/.test(message) && !/step or metrics/.test(message)) return tell('モデルとトークナイザーが一致しません', `トークナイザーを作り直すと、以前のチェックポイントは使えなくなります。元の data/ を戻すか、学習し直してください。詳細: ${message}`);
  if (/tokenizer\.json|train tokenizer first/.test(message)) return tell('トークナイザーが未学習です', 'データを準備してトークナイザーを学習すると使えるようになります。', [CMD.data, CMD.tokenizer]);
  if (/(train|val)\.(bin|json)\b/.test(message)) return tell('学習データがありません', 'データの準備とトークナイザー学習を先に実行してください。', [CMD.data, CMD.tokenizer]);
  if (/No such file/.test(message) && /dpo-demo|grpo-demo/.test(message)) {
    const demo = message.includes('dpo-demo') ? 'dpo-demo' : 'grpo-demo';
    return tell('学習データを確認してください', message, [`uv run llm data prepare ${demo}`]);
  }
  if (/sft-demo\.jsonl/.test(message)) return tell('SFT データがありません', 'デモ用の対話データを作成してから開始してください。', [CMD.sftData]);
  if (/\.pt\b/.test(message) && !/invalid checkpoint|cannot resume/.test(message)) return tell('チェックポイントがありません', `先に事前学習を実行してください。詳細: ${message}`, [CMD.pretrain]);
  if (/output run exists/.test(message)) return tell('出力先が使用済みです', '新しい Run ID を入力してください。');
  if (/run exists/.test(message)) return tell('同じ Run ID が既にあります', '別の Run ID を指定するか、詳細設定の「チェックポイントから再開」を有効にしてください。');
  if (/training settings changed|cannot resume/.test(message)) return tell('再開できません', `再開には保存時と同じ設定が必要です (変えられるのは最大ステップだけです)。詳細: ${message}`);
  if (/out of memory/i.test(message)) return tell('GPU メモリが足りません', 'バッチサイズを下げて勾配累積を増やすか、小さいプリセットを選んでください。');
  if (status === 404 && message === 'Export not found') return tell('書き出し済みモデルが見つかりません', '書き出し一覧を更新して選び直してください。');
  if (/Invalid export/.test(message)) return tell('書き出し済みモデルを読み込めません', 'ファイルを確認し、新しい出力名で書き出し直してください。');
  if (/context_len/.test(message)) return tell('プロンプトが長すぎます', 'このモデルのコンテキスト長を超えています。入力を短くするか、最大トークン数を下げてください。');
  if (status === 422) return tell('入力内容を確認してください (422)', message);
  if (status === 404) return tell('見つかりません (404)', `一覧を更新して選び直してください。詳細: ${message}`);
  return tell('処理に失敗しました', `サーバーのログを確認してください。詳細: ${message}`);
}

function notice({ title, text, commands }, { error = true, actions = [] } = {}) {
  return h('div', { class: `notice${error ? ' notice-error' : ''}` },
    icon('alert'),
    h('div', { class: 'notice-body' },
      h('strong', null, title),
      text ? h('p', null, text) : null,
      commands ? commandList(commands) : null,
      actions,
    ),
  );
}

const errorNotice = (error, options) => notice(advise(error.status, error.message), options);

function emptyState(title, text, { commands, actions = [] } = {}) {
  return h('div', { class: 'empty' },
    h('strong', null, title),
    text ? h('p', null, text) : null,
    commands ? commandList(commands) : null,
    actions,
  );
}

let offline = false;
function setOffline(value) {
  if (offline === value) return;
  offline = value;
  const box = $('#offline');
  box.hidden = !value;
  box.replaceChildren(...(value ? [notice(advise(0, ''), {
    actions: h('button', { type: 'button', class: 'btn btn-small', onclick: () => location.reload() }, icon('refresh'), '再読み込み'),
  })] : []));
}

/* ================= ヘッダー・テーマ・タブ ================= */

function envBadge(label, ok, title) {
  return h('li', { class: 'badge', 'data-ok': ok === undefined ? null : String(ok), title },
    ok === undefined ? null : icon(ok ? 'check' : 'x'),
    ok === false ? `${label} 非対応` : label,
  );
}

async function loadEnv() {
  const list = $('#env');
  try {
    state.env = await api('/api/env');
  } catch {
    state.env = null;
    list.replaceChildren(h('li', null, h('button', { type: 'button', class: 'btn btn-small', onclick: loadEnv }, icon('refresh'), 'GPU 情報を再取得')));
    renderGuideEstimate();
    renderJobMethod();
    return;
  }
  const env = state.env;
  const device = env.gpu ?? (env.device === 'cuda' ? 'CUDA' : 'CPU 実行');
  list.replaceChildren(
    envBadge(env.arch ? `${device} / ${env.arch}` : device, undefined, env.cuda ? `CUDA ${env.cuda}` : 'CUDA は使われていません'),
    envBadge(env.vram ? `VRAM ${fmtBytes(env.vram)}` : 'VRAM なし'),
    envBadge('BF16', Boolean(env.bf16)),
    envBadge('SDPA', Boolean(env.sdpa), env.error),
  );
  renderPresetCards();
  renderGuideEstimate();
  renderJobMethod();
  renderInspector();
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const light = theme === 'light';
  const button = $('#theme-toggle');
  button.setAttribute('aria-pressed', String(light));
  button.replaceChildren(icon(light ? 'moon' : 'sun'));
}

const currentTab = () => TABS.find((name) => !$(`#panel-${name}`).hidden) ?? 'training';

function selectTab(name, focus = false, { keepCheckpoints = false } = {}) {
  for (const id of TABS) {
    const tab = $(`#tab-${id}`);
    const active = id === name;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    $(`#panel-${id}`).hidden = !active;
    if (active && focus) tab.focus();
  }
  if (name === 'inspector' && !evalSuite.revision) refreshEvalSuiteLists();
  if (name === 'radar') loadRadar();
  if (name === 'tokenizer') initializeTokenizer();
  else pauseBpe();
  if (name === 'guide' || name === 'training') refreshGuide();
  if (name === 'inspector' || name === 'chat') {
    if (keepCheckpoints) refreshExports();
    else refreshModels();
  }
  history.replaceState(null, '', `#${name}`);
}

function bindTabs() {
  for (const name of TABS) $(`#tab-${name}`).addEventListener('click', () => selectTab(name));
  $('.tabs').addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const index = TABS.indexOf(currentTab());
    const next = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: TABS.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectTab(TABS[(next + TABS.length) % TABS.length], true);
  });
  addEventListener('hashchange', () => {
    const name = location.hash.slice(1);
    if (TABS.includes(name)) selectTab(name);
  });
}

/* ================= Model Radar ================= */

let radarItems = null;

function useRadarModel(item) {
  selectTab('training');
  const form = $('#job-form');
  clearClone();
  form.elements.kind.value = 'hf-sft';
  syncJobKind();
  const model = $('#f-model');
  model.value = item.local_dir;
  model.dispatchEvent(new Event('input', { bubbles: true }));
  if (!item.local_ready) {
    $('#radar-setup').replaceChildren(notice({
      title: 'ベースモデルが未配置です',
      text: '学習前に studio/ で次のコマンドを実行してください。',
      commands: [item.download_command],
    }, { error: false }));
  }
  model.focus();
}

let radarJob = null;
let radarTimer;
let radarPolling = false;

function downloadProgress(job) {
  const count = (value, total, format) => format(value) + (total == null ? '' : ' / ' + format(total));
  const pct = job.progress_pct;
  return h('div', { class: 'radar-progress' },
    h('progress', { max: 100, value: pct, 'aria-label': job.model_id + ' のダウンロード' }),
    h('span', null, [
      job.message, pct == null ? null : pct + '%',
      count(job.downloaded_files, job.total_files, fmtInt) + ' ファイル',
      count(job.downloaded_bytes, job.total_bytes, fmtBytes),
    ].filter(Boolean).join(' · ')));
}

function scheduleRadarPoll() {
  clearTimeout(radarTimer);
  if (radarJob?.status === 'running' && radarJob.job_id && !radarPolling) {
    radarTimer = setTimeout(() => updateDownload(radarJob.model_id), 800);
  }
}

async function updateDownload(modelId, start = false) {
  if (start) {
    if (radarJob?.status === 'running') return;
    radarJob = { model_id: modelId, status: 'running', message: '準備中', downloaded_files: 0, downloaded_bytes: 0 };
    renderRadar();
    $('#radar-results .radar-progress')?.parentElement.focus({ preventScroll: true });
  }
  radarPolling = true;
  try {
    radarJob = start
      ? await api('/api/models/radar/download', { body: { model_id: modelId } })
      : await api('/api/models/radar/downloads/' + encodeURIComponent(radarJob.job_id));
  } catch (error) {
    radarJob = { model_id: modelId, status: 'failed', error: error.message,
      message: start ? 'ダウンロードを開始できません' : '進捗を取得できません' };
  } finally {
    radarPolling = false;
  }
  if (radarJob.status === 'running') {
    $('#radar-results .radar-progress')?.replaceWith(downloadProgress(radarJob));
    scheduleRadarPoll();
    return;
  }
  clearTimeout(radarTimer);
  const item = radarItems?.find((entry) => entry.id === modelId);
  if (item && radarJob.status === 'completed') item.local_ready = true;
  const focused = document.activeElement === $('#radar-results .radar-progress')?.parentElement;
  renderRadar();
  if (focused) $('#radar-results .radar-feedback .notice')?.parentElement.focus({ preventScroll: true });
  announce(modelId + ' ' + radarJob.message);
}

function radarRow(item) {
  const job = radarJob?.model_id === item.id ? radarJob : null;
  const result = h('div', { class: 'radar-feedback', tabindex: '-1', role: job?.status === 'failed' ? 'alert' : 'status' });
  const setup = () => h('button', { type: 'button', class: 'btn', onclick: () => useRadarModel(item) }, 'HF SFT に設定');
  if (job?.status === 'running') result.append(downloadProgress(job));
  if (job?.status === 'completed') result.append(notice({ title: job.message, text: item.local_dir },
    { error: false, actions: setup() }));
  if (job?.status === 'failed') result.append(notice({ title: job.message, text: job.error }));
  const feedback = h('div', { class: 'radar-feedback', role: 'status' });
  async function copy() {
    try {
      await navigator.clipboard.writeText(item.download_command);
      feedback.textContent = '取得コマンドをコピーしました';
    } catch {
      const code = h('code', { tabindex: '0' }, item.download_command);
      feedback.replaceChildren('コピーできませんでした。次のコマンドを手動でコピーしてください。', code);
      code.focus();
      getSelection().selectAllChildren(code);
    }
  }
  const metric = (label, value) => h('div', null, h('dt', null, label), h('dd', null, fmtInt(value)));
  const badge = (text) => h('span', { class: 'badge' }, text);
  return h('li', { class: 'radar-row' },
    h('div', null,
      h('h3', null, item.name),
      h('code', null, item.id),
      h('div', { class: 'radar-badges' },
        badge(item.estimated_params_b == null ? 'サイズ不明' : '推定 ' + item.estimated_params_b + 'B'),
        item.lightweight_candidate && badge('軽量候補'),
        item.local_ready && badge('ローカル配置済み'))),
    h('dl', null, metric('トレンド', item.trending_score), metric('DL', item.downloads), metric('いいね', item.likes)),
    h('div', { class: 'radar-actions' },
      h('button', {
        type: 'button', class: 'btn radar-download', disabled: item.local_ready || radarJob?.status === 'running',
        onclick: () => updateDownload(item.id, true),
      }, item.local_ready ? '配置済み' : job?.status === 'running' ? '取得中' : 'ダウンロード'),
      job?.status !== 'completed' && setup(),
      h('button', { type: 'button', class: 'btn btn-quiet', onclick: copy }, icon('copy'), '取得コマンドをコピー')),
    result, feedback);
}

// Keep filtering interactive even when a Hub refresh has timed out.
function renderRadar() {
  if (!radarItems) return;
  const query = $('#radar-query').value.trim().toLowerCase();
  const light = $('#radar-light').checked;
  const sort = $('#radar-sort').value;
  const items = radarItems.filter((item) => (!light || item.lightweight_candidate) &&
    [item.id, ...item.tags].some((text) => text.toLowerCase().includes(query)));
  const key = sort === 'trending' ? 'trending_score' : sort;
  items.sort((a, b) => sort === 'params'
    ? (a.estimated_params_b ?? Infinity) - (b.estimated_params_b ?? Infinity)
    : b[key] - a[key]);
  $('#radar-status').textContent = items.length + ' 件 / 全 ' + radarItems.length + ' 件';
  function reset() {
    $('#radar-query').value = '';
    $('#radar-light').checked = false;
    $('#radar-sort').value = 'trending';
    $('#radar-query').focus();
    renderRadar();
  }
  $('#radar-results').replaceChildren(items.length
    ? h('ul', null, items.map(radarRow))
    : emptyState('該当するモデルがありません', '', {
      actions: h('button', { type: 'button', class: 'btn', onclick: reset }, '絞り込みをリセット'),
    }));
}

async function loadRadar(refresh = false) {
  const button = $('#radar-refresh');
  if (button.disabled) return;
  button.disabled = true;
  const results = $('#radar-results');
  const warning = $('#radar-warning');
  clearTimeout(radarTimer);
  if (radarJob?.status !== 'running') radarJob = null;
  radarItems = null;
  results.setAttribute('aria-busy', 'true');
  results.replaceChildren();
  warning.hidden = true;
  $('#radar-status').textContent = 'モデル一覧を取得中…';
  try {
    const data = await api('/api/models/radar?refresh=' + refresh);
    radarItems = data.items;
    if (radarJob) {
      const item = radarItems.find((entry) => entry.id === radarJob.model_id);
      if (item) item.local_ready = radarJob.status === 'completed';
    }
    $('#radar-updated').textContent = '最終更新 ' + new Date(data.updated_at).toLocaleString('ja-JP');
    if (data.warning || data.cached) {
      warning.hidden = false;
      warning.replaceChildren(notice({
        title: data.stale ? 'オフラインのため前回取得した一覧を表示しています'
          : data.cached ? ['キャッシュを表示しています', h('span', { class: 'nowrap' }, '（有効期限 6 時間）')]
            : '保存に失敗しました',
        text: data.warning,
      }, { error: Boolean(data.warning) }));
    }
    renderRadar();
  } catch (error) {
    $('#radar-updated').textContent = '';
    $('#radar-status').textContent = 'モデル一覧を取得できませんでした';
    results.replaceChildren(notice({ title: '取得エラー', text: error.message }, {
      actions: h('button', { type: 'button', class: 'btn', onclick: () => loadRadar(true) }, '再試行'),
    }));
  } finally {
    results.removeAttribute('aria-busy');
    button.disabled = false;
    scheduleRadarPoll();
  }
}

function bindRadar() {
  $('#radar-refresh').addEventListener('click', () => loadRadar(true));
  $('.radar-filters').addEventListener('input', renderRadar);
  const clearSetup = () => $('#radar-setup').replaceChildren();
  $('#f-model').addEventListener('input', clearSetup);
  $('#job-form').addEventListener('reset', clearSetup);
}

/* ================= 用語検索 ================= */

// 各項目は日本語名、英語名・略称、説明、任意の移動先タブの順。
const GLOSSARY = {
  training: [
    ['事前学習', 'Pretrain / Pretraining', '大量の文章から次のトークンを予測し、モデルに言語のパターンを学ばせる段階です。'],
    ['コーパス', 'Corpus', '学習や評価に使うために集めた文章のまとまりです。', 'guide'],
    ['交差エントロピー損失', 'Loss / Cross-Entropy Loss', '次の正解トークンに割り当てた確率が低いほど大きくなる値です。学習ではこの値を小さくします。'],
    ['アダム W', 'AdamW', '勾配の移動平均を使って重みごとの更新量を調整し、重み減衰を別に適用する最適化手法です。'],
    ['学習率', 'Learning Rate / LR / Cosine Decay', '重みを一度にどれだけ更新するかを調整する係数です。コサイン減衰では余弦曲線に沿って学習率を下げます。'],
    ['ウォームアップ', 'Warmup', '学習の最初に、学習率を小さな値から徐々に上げて更新を安定させる方法です。'],
    ['勾配クリッピング', 'Gradient Clipping', '勾配の大きさが上限を超えたとき、方向を保って縮め、重みが一度に大きく変わるのを防ぎます。'],
    ['勾配累積', 'Gradient Accumulation / Grad Accum', '複数の小さなバッチで計算した勾配をためてから、一度まとめて重みを更新する方法です。'],
    ['16 ビット浮動小数点形式', 'BF16 / bfloat16', '32 ビットの浮動小数点数と同じ幅の指数部を持つ 16 ビット形式です。細かい精度を抑えて、扱える数の範囲を保ちます。'],
    ['PyTorch のモデルコンパイル', 'torch.compile', 'PyTorch がモデルの計算をまとめて最適化する機能です。最初の実行に時間がかかる場合があります。'],
    ['GPU メモリ', 'VRAM', 'GPU がモデルの重みや計算途中のデータを置くメモリです。容量は扱えるモデルやバッチの大きさに関わります。', 'inspector'],
  ],
  tokenizer: [
    ['バイト対符号化', 'BPE / Byte Pair Encoding', '隣り合う記号のうち頻繁に出る組を繰り返し結合し、トークンの語彙を作る方法です。'],
    ['トークン', 'Token', '文章をモデルが扱えるように分けた単位です。モデルにはそれぞれのトークンを整数 ID として渡します。'],
    ['語彙サイズ', 'Vocab Size / Vocabulary Size', 'トークナイザーが区別できるトークン ID の総数です。制御用の特殊トークンも含みます。'],
  ],
  inspector: [
    ['埋め込み', 'Embedding', 'トークン ID を、モデルが計算に使える学習可能な数値ベクトルに変換します。'],
    ['二乗平均平方根による正規化', 'RMSNorm / Root Mean Square Normalization', '各成分を二乗平均平方根に基づく値で割り、ベクトルの大きさを整える正規化です。'],
    ['回転位置埋め込み', 'RoPE / Rotary Position Embedding', 'トークンの位置に応じて Query と Key を回転させ、注意機構で相対位置を扱えるようにします。'],
    ['注意機構', 'Attention', 'Query と Key の一致度に応じて各位置の Value を重み付けし、必要な情報を集める仕組みです。'],
    ['因果マスク', 'Causal Mask', '次のトークンを予測するとき、その予測位置から見て未来にあたる入力を参照できないようにします。'],
    ['グループ化クエリ注意', 'GQA / Grouped Query Attention', '複数の Query ヘッドをグループに分け、同じグループのヘッドで Key と Value を共有します。'],
    ['スケール付き内積注意', 'SDPA / Scaled Dot-Product Attention', 'Query と Key の内積をキー次元の平方根で割り、softmax で得た重みを使って Value を合成します。'],
    ['スウィグルー', 'SwiGLU / Swish-Gated Linear Unit', '二つの線形変換の結果のうち、片方に SiLU をかけてから要素ごとに掛け合わせ、情報の通し方を調整します。'],
    ['残差接続', 'Residual Connection', '層の出力にその層へ入る前の入力を足し、情報や勾配をモデルの深い部分まで伝えやすくします。'],
    ['重み共有', 'Weight Tying', '入力の埋め込みと出力の語彙スコア計算で同じ重み行列を使い、学習するパラメータ数を減らします。'],
  ],
  posttrain: [
    ['教師あり微調整', 'SFT / Supervised Fine-Tuning', '事前学習済みモデルを指示と模範回答の例で学習させ、指示に沿った応答を出せるようにします。'],
    ['アシスタント応答の損失マスク', 'Assistant Loss Masking', '会話全体を文脈として入力し、アシスタントの回答部分だけを損失の計算対象にする方法です。'],
    ['低ランク適応', 'LoRA / Low-Rank Adaptation', '元の重みを固定し、小さな行列の積で表した重みの差分だけを学習する微調整手法です。'],
    ['アダプターマージ', 'Adapter Merge', 'LoRA が学んだ差分を元の重みに足し込み、一つのモデルの重みとしてまとめる操作です。'],
    ['直接選好最適化', 'DPO / Direct Preference Optimization', '同じ指示への好ましい回答と好ましくない回答を比べ、参照モデルを基準に好ましい回答をより選ぶように学習します。'],
    ['参照モデル', 'Reference Model', '選好学習などで、更新中のモデルが回答の確率をどれだけ変えたか比べるための固定モデルです。'],
    ['選好のスコア差', 'Margin', '好ましい回答と好ましくない回答に学習が付けたスコアの差です。正なら好ましい回答を高く評価しています。'],
    ['グループ相対方策最適化・検証可能報酬による強化学習', 'GRPO / Group Relative Policy Optimization / RLVR / Reinforcement Learning with Verifiable Rewards', 'GRPO は同じ問題への複数の回答の報酬を比べて学習します。RLVR では正誤判定などで検証できる結果を報酬に使います。'],
    ['KL ペナルティ', 'KL Penalty / Kullback-Leibler Divergence', '学習中のモデルと参照モデルの確率分布のずれに応じて罰則を加え、出力の傾向が離れすぎるのを抑えます。'],
    ['ハギングフェイス', 'Hugging Face / PEFT / safetensors', 'モデルやアダプターを共有する基盤です。PEFT は LoRA などを扱うライブラリ、safetensors は重みを保存する形式です。', 'chat'],
  ],
  chat: [
    ['KV キャッシュ', 'KV Cache / Key-Value Cache', '生成済みトークンの Key と Value を保持し、次のトークンを生成するたびに計算し直す手間を省きます。'],
    ['パープレキシティ', 'Perplexity / PPL', 'トークンあたりの平均交差エントロピーを指数にした値です。同じデータとトークナイザーなら、低いほど正解を予測できています。', 'training'],
    ['温度', 'Temperature', '候補のスコアを温度で割って選ばれやすさを調整します。温度が低いほど上位の候補に確率が集中し、0 では最上位を選びます。'],
    ['上位 K 件のサンプリング', 'Top-K', '次のトークンを選ぶとき、確率が高い順に K 個だけを候補に残す方法です。'],
    ['累積確率によるサンプリング', 'Top-P / Nucleus Sampling', '確率が高い順に足し、累積確率が P 以上になる最小の候補集合から次のトークンを選びます。'],
    ['繰り返しペナルティ', 'Repetition Penalty', 'すでに出たトークンのスコアを下げ、同じ表現が繰り返されにくくなるよう調整します。'],
  ],
};

function bindGlossary() {
  const trigger = $('#glossary-open');
  const dialog = $('#glossary-dialog');
  const query = $('#glossary-query');
  const category = $('#glossary-category');
  const count = $('#glossary-count');
  const empty = $('#glossary-empty');
  const list = $('#glossary-list');
  const results = $('.glossary-results', dialog);
  let opener;

  const normalize = (value) => value.normalize('NFKC').toLowerCase();
  const cards = Object.entries(GLOSSARY).flatMap(([group, terms]) => {
    const label = [...category.options].find((option) => option.value === group).text;
    return terms.map(([ja, en, definition, tab = group === 'posttrain' ? 'training' : group]) => {
      const tabLabel = $(`#tab-${tab}`).textContent.trim();
      const card = h('li', { class: 'glossary-card' },
        h('h3', null, ja),
        h('p', { class: 'hint' }, en),
        h('span', { class: 'badge' }, label),
        h('p', null, definition),
        h('button', {
          class: 'btn btn-quiet', type: 'button',
          onclick: () => {
            dialog.close();
            selectTab(tab, true);
          },
        }, `${tabLabel} を開く`),
      );
      return { group, card, searchable: normalize([ja, en, definition].join(' ')) };
    });
  });
  list.append(...cards.map(({ card }) => card));

  function filter() {
    const words = normalize(query.value).trim().split(/\s+/u);
    let hits = 0;
    for (const { group, card, searchable } of cards) {
      card.hidden = (category.value !== '' && category.value !== group) ||
        !words.every((word) => searchable.includes(word));
      if (!card.hidden) hits++;
    }
    const message = `${hits} 件`;
    if (count.textContent !== message) count.textContent = message;
    empty.hidden = hits > 0;
    results.scrollTop = 0;
  }

  function open(from) {
    if (dialog.open) return;
    opener = from instanceof HTMLElement && from !== document.body ? from : trigger;
    dialog.showModal();
    query.focus();
    query.select();
  }

  function close() {
    dialog.close();
    (opener?.isConnected ? opener : trigger).focus({ preventScroll: true });
  }

  trigger.addEventListener('click', () => open(trigger));
  $('#glossary-close').addEventListener('click', close);
  dialog.addEventListener('cancel', (event) => {
    event.preventDefault();
    close();
  });

  // カードや入力欄から背景へのドラッグでは閉じない。
  const onBackdrop = (event) => {
    if (event.target !== dialog) return false;
    const { left, right, top, bottom } = dialog.getBoundingClientRect();
    return event.clientX < left || event.clientX >= right || event.clientY < top || event.clientY >= bottom;
  };
  let pressedBackdrop = false;
  dialog.addEventListener('pointerdown', (event) => { pressedBackdrop = onBackdrop(event); });
  dialog.addEventListener('click', (event) => {
    if (pressedBackdrop && onBackdrop(event)) close();
    pressedBackdrop = false;
  });

  dialog.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      close();
      return;
    }
    if (event.key !== 'Tab' || event.defaultPrevented) return;
    const controls = $$('button, input, select', dialog).filter((control) => control.getClientRects().length);
    const edge = event.shiftKey ? controls[0] : controls.at(-1);
    if (document.activeElement !== edge) return;
    event.preventDefault();
    (event.shiftKey ? controls.at(-1) : controls[0]).focus();
  });

  query.addEventListener('input', filter);
  category.addEventListener('change', filter);
  $('#glossary-clear').addEventListener('click', () => {
    query.value = '';
    category.value = '';
    filter();
    query.focus();
  });
  filter();

  document.addEventListener('keydown', (event) => {
    if ($('#dataset-dialog').open || $('#delete-dialog').open || event.defaultPrevented || event.isComposing || event.keyCode === 229 || event.altKey) return;
    const target = event.target;
    const editing = target instanceof HTMLElement &&
      (target.isContentEditable || target.closest('input, textarea, select, [role="textbox"]'));
    const command = (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k';
    const slash = !event.ctrlKey && !event.metaKey && event.key === '/' && !editing;
    if (!command && (!slash || dialog.open)) return;
    event.preventDefault();
    if (dialog.open) query.focus();
    else open(document.activeElement);
  });
}

/* ================= グラフ ================= */

function niceTicks(min, max, count = 4) {
  const minPad = Math.max(Math.abs(min), Math.abs(max), Number.MIN_VALUE / Number.EPSILON)
    * Number.EPSILON * 4;
  if (max - min < minPad) {
    min = Math.max(-Number.MAX_VALUE, min - minPad);
    max = Math.min(Number.MAX_VALUE, max + minPad);
  }
  const span = max - min;
  const raw = Number.isFinite(span) ? span / count : max / count - min / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find((m) => m * power >= raw) * power;
  if (!(step > 0) || !Number.isFinite(step)) return [min, max];
  const ticks = [];
  const start = Math.floor(min / step);
  const end = Math.ceil(max / step);
  for (let offset = 0; offset < 20 && start + offset <= end; offset++) {
    const tick = (start + offset) * step;
    if (!Number.isFinite(tick)) {
      ticks.push(tick < 0 ? min : max);
      continue;
    }
    if (ticks.length && tick <= ticks.at(-1)) break;
    ticks.push(tick);
  }
  return ticks.length >= 2 && ticks[0] <= min && ticks.at(-1) >= max ? ticks : [min, max];
}

/** 点が画素より多い場合、区間ごとの最小・最大だけ残して形を保つ。 */
function decimate(points, buckets) {
  if (points.length <= buckets * 2) return points;
  const size = points.length / buckets;
  const out = [points[0]];
  for (let b = 0; b < buckets; b++) {
    const part = points.slice(Math.floor(b * size), Math.floor((b + 1) * size));
    if (!part.length) continue;
    let low = part[0];
    let high = part[0];
    for (const p of part) {
      if (p[1] < low[1]) low = p;
      if (p[1] > high[1]) high = p;
    }
    out.push(...(low[0] < high[0] ? [low, high] : [high, low]));
  }
  out.push(points.at(-1));
  return out;
}

function createChart(container, { name, series, format, fromZero = false, zeroText,
  emptyText = '最初のステップを待っています', showMissing = false, onOverlap }) {
  const svg = s('svg', { tabindex: '0', role: 'group' });
  const tooltip = h('div', { class: 'tooltip', hidden: true });
  container.append(svg, tooltip);
  let rows = [];
  let hover = null; // 参照中の step
  let geometry = null;

  const rowIndex = (step) => {
    let low = 0;
    let high = rows.length - 1;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (rows[mid].step < step) low = mid + 1;
      else high = mid;
    }
    return low > 0 && step - rows[low - 1].step < rows[low].step - step ? low - 1 : low;
  };

  function draw() {
    const width = container.clientWidth;
    const height = container.clientHeight;
    if (!width || !height) return;
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const points = series.map((line) => rows.filter((r) => Number.isFinite(r[line.key])).map((r) => [r.step, r[line.key]]));
    const values = points.flat().map((p) => p[1]);
    const blank = !values.length ? emptyText : zeroText && values.every((v) => v === 0) ? zeroText : null;
    if (blank) {
      onOverlap?.(false);
      geometry = null;
      tooltip.hidden = true;
      svg.setAttribute('aria-label', `${name}のグラフ。${blank}`);
      svg.replaceChildren(s('text', { class: 'tick', x: width / 2, y: height / 2, 'text-anchor': 'middle' }, blank));
      return;
    }
    let min = values.reduce((a, b) => Math.min(a, b), fromZero ? 0 : Infinity);
    let max = values.reduce((a, b) => Math.max(a, b), fromZero ? 0 : -Infinity);
    if (min === max) {
      const pad = Math.abs(max) * 0.1 || 1;
      if (Number.isFinite(max + pad)) max += pad;
      if (!fromZero && Number.isFinite(min - pad)) min -= pad;
    }
    const ticks = niceTicks(min, max);
    min = ticks[0];
    max = ticks.at(-1);
    const runComparison = series[0]?.tone.startsWith('run-');
    const box = runComparison
      ? { left: Math.max(62, ...ticks.map((tick) => format(tick).length * 7 + 12)), right: width - 12, top: 12, bottom: height - 26 }
      : { left: 62, right: width - 10, top: 8, bottom: height - 22 };
    const first = rows[0].step;
    const last = rows.at(-1).step;
    const normalize = (low, high) => {
      const scale = Number.isFinite(high - low) ? 1 : 2;
      const span = high / scale - low / scale;
      return (value) => span ? (value / scale - low / scale) / span : 0.5;
    };
    const stepRatio = normalize(first, last);
    const valueRatio = normalize(min, max);
    const x = (step) => box.left + stepRatio(step) * (box.right - box.left);
    const y = (value) => box.bottom - valueRatio(value) * (box.bottom - box.top);
    onOverlap?.(rows.some((row) => {
      const ys = series.map(({ key }) => row[key]).filter(Number.isFinite).map(y);
      return ys.some((a, i) => ys.some((b, j) => j < i && Math.abs(a - b) <= 10 + 1e-6));
    }));
    function marker(line, row, radius) {
      const value = row[line.key];
      if (runComparison) {
        const group = series.filter((item) => row[item.key] === value);
        if (group.length > 1) radius = [3, 5, 7, 10][group.length - 1 - group.indexOf(line)];
      }
      return chartMarker(line.tone, x(row.step), y(value), radius);
    }
    geometry = { x, marker, box, width, first, last };

    const nodes = [];
    for (const tick of ticks) {
      nodes.push(s('line', { class: 'grid-line', x1: box.left, x2: box.right, y1: y(tick), y2: y(tick) }));
      nodes.push(s('text', { class: 'tick', x: box.left - 8, y: y(tick) + 3.5, 'text-anchor': 'end' }, format(tick)));
    }
    const steps = first === last ? [first] : [...new Set([first, Math.round(first / 2 + last / 2), last])];
    steps.forEach((step, i) => {
      const anchor = steps.length === 1 ? 'middle' : i === 0 ? 'start' : i === steps.length - 1 ? 'end' : 'middle';
      nodes.push(s('text', { class: 'tick', x: x(step), y: height - 6, 'text-anchor': anchor }, fmtInt(step)));
    });
    const runMarkers = [];
    series.forEach((line, i) => {
      const data = points[i];
      if (!data.length) return;
      const path = decimate(data, Math.round(box.right - box.left))
        .map(([step, value], n) => `${n ? 'L' : 'M'}${x(step)} ${y(value)}`).join('');
      nodes.push(s('path', { class: `series series-${line.tone}`, d: path }));
      const marks = line.markers && data.length <= 60 ? data
        : runComparison && data.length > 1 ? [data[0], data.at(-1)] : [data.at(-1)];
      for (const [step, value] of marks) {
        if (runComparison) runMarkers.push(marker(line, rows[rowIndex(step)], 4));
        else nodes.push(chartMarker(line.tone, x(step), y(value)));
      }
    });
    nodes.push(...runMarkers);
    const latest = series.map((line, i) => (points[i].length ? `${line.label} ${format(points[i].at(-1)[1])}` : null)).filter(Boolean).join('、');
    svg.setAttribute('aria-label', `${name}のグラフ。最新は ${latest}。左右の矢印キーで各ステップの値を確認できます`);
    nodes.push(s('g', { class: 'cursor' }));
    svg.replaceChildren(...nodes);
    drawCursor();
  }

  function drawCursor() {
    const layer = $('.cursor', svg);
    if (hover === null || !geometry || !layer) {
      tooltip.hidden = true;
      layer?.replaceChildren();
      return;
    }
    const row = rows[rowIndex(hover)];
    const { x, marker, box, width } = geometry;
    const cx = x(row.step);
    const crosshair = s('line', { class: 'crosshair', x1: cx, x2: cx, y1: box.top, y2: box.bottom });
    const marks = [];
    const lines = [h('strong', null, `step ${fmtInt(row.step)}`)];
    for (const line of series) {
      const value = row[line.key];
      const measured = Number.isFinite(value);
      if (measured) marks.push(marker(line, row, 5));
      if (measured || showMissing) {
        lines.push(h('span', null, series.length > 1 ? seriesKey(line.tone) : null, h('span', null, `${line.label} ${format(value)}`)));
      }
    }
    layer.replaceChildren(crosshair, ...marks);
    tooltip.replaceChildren(...lines);
    tooltip.hidden = false;
    const left = cx + 12 + tooltip.offsetWidth > width ? cx - 12 - tooltip.offsetWidth : cx + 12;
    tooltip.style.left = `${Math.max(0, left)}px`;
  }

  svg.addEventListener('pointermove', (event) => {
    if (!geometry) return;
    const { box, first, last } = geometry;
    const px = event.clientX - svg.getBoundingClientRect().left;
    const ratio = Math.min(1, Math.max(0, (px - box.left) / (box.right - box.left)));
    hover = (1 - ratio) * first + ratio * last;
    drawCursor();
  });
  svg.addEventListener('pointerleave', () => { hover = null; drawCursor(); });
  svg.addEventListener('blur', () => { hover = null; drawCursor(); });
  svg.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && hover !== null) {
      event.preventDefault();
      hover = null;
      drawCursor();
      return;
    }
    if (!geometry) return;
    const index = hover === null ? rows.length - 1 : rowIndex(hover);
    const next = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: rows.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const row = rows[Math.min(rows.length - 1, Math.max(0, next))];
    hover = row.step;
    drawCursor();
    announce([...tooltip.children].map((item) => item.textContent).join('、'));
  });
  new ResizeObserver(draw).observe(container);

  return {
    update(next, options) {
      if (options) {
        ({ name, series, format, fromZero = false } = options);
        hover = null;
        if (!next.length) {
          geometry = null;
          tooltip.hidden = true;
          svg.replaceChildren();
        }
      }
      rows = next;
      draw();
    },
  };
}

function chartMarker(tone, cx, cy, radius = 4) {
  const attrs = { class: `dot dot-${tone}` };
  switch (tone) {
    case 'run-1':
      return s('rect', { ...attrs, x: cx - radius, y: cy - radius, width: 2 * radius, height: 2 * radius });
    case 'run-2':
      return s('polygon', { ...attrs, points: `${cx},${cy - radius} ${cx + radius},${cy + radius} ${cx - radius},${cy + radius}` });
    case 'run-3':
      return s('polygon', { ...attrs, points: `${cx},${cy - radius} ${cx + radius},${cy} ${cx},${cy + radius} ${cx - radius},${cy}` });
    default:
      return s('circle', { ...attrs, cx, cy, r: radius });
  }
}

function seriesKey(tone) {
  if (tone.startsWith('run-')) {
    return s('svg', { class: 'run-compare-key', viewBox: '0 0 28 22', 'aria-hidden': 'true' },
      s('line', { class: `series series-${tone}`, x1: 1, x2: 27, y1: 11, y2: 11 }),
      chartMarker(tone, 14, 11));
  }
  return h('i', { class: `key key-${tone}`, 'aria-hidden': 'true' });
}

/* ================= Training Monitor ================= */

const extraMetrics = [
  { key: 'margin', label: 'Margin', format: fmtLoss },
  { key: 'accuracy', label: 'Accuracy', format: fmtLoss },
  { key: 'reward_chosen', label: 'Chosen reward', format: fmtLoss },
  { key: 'reward_rejected', label: 'Rejected reward', format: fmtLoss },
  { key: 'reward', label: 'Reward', format: fmtLoss },
  { key: 'val_reward', label: 'Val reward', format: fmtLoss },
  { key: 'reward_std', label: 'Reward std', format: fmtLoss },
  { key: 'kl', label: 'KL', format: fmtLoss },
  { key: 'clip_fraction', label: 'Clip fraction', format: fmtLoss },
  { key: 'zero_advantage_fraction', label: 'Zero adv', format: fmtLoss },
  { key: 'optimizer_steps', label: 'Opt steps', format: fmtInt },
  { key: 'trainable_params', label: '学習対象パラメータ', format: fmtInt, chartFormat: fmtCount },
];

function measuredMetrics() {
  return extraMetrics.filter(({ key }) => state.rows.some((row) => Number.isFinite(row[key])));
}

let charts = [];

function createCharts() {
  charts = [
    createChart($('#chart-loss'), {
      name: 'Loss',
      format: fmtLoss,
      series: [
        { key: 'loss', label: 'Train', tone: 'train' },
        { key: 'val_loss', label: 'Val', tone: 'val', markers: true },
      ],
    }),
    createChart($('#chart-lr'), { name: '学習率', format: fmtLr, fromZero: true, series: [{ key: 'lr', label: 'lr', tone: 'train' }] }),
    createChart($('#chart-tps'), { name: 'Tokens/秒', format: fmtRate, fromZero: true, series: [{ key: 'tokens_per_second', label: 'tok/s', tone: 'train' }] }),
    createChart($('#chart-vram'), { name: 'VRAM 使用量', format: (v) => (v ? fmtBytes(v) : '0'), fromZero: true, zeroText: 'CPU 実行のため VRAM は 0 です', series: [{ key: 'vram', label: 'VRAM', tone: 'train' }] }),
  ];
  for (const metric of extraMetrics) {
    const { key, label, format, chartFormat = format } = metric;
    const plot = h('div', { class: 'plot', id: `chart-${key}` });
    metric.figure = h('figure', { class: 'chart', hidden: true },
      h('figcaption', null, h('h3', null, label)), plot);
    $('.charts').append(metric.figure);
    metric.chart = createChart(plot, {
      name: label, format: chartFormat,
      series: [{ key, label, tone: 'train', markers: true }],
    });
  }
}

let renderQueued = false;
function scheduleRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    renderRun();
  });
}

let samplesKey = '';
function renderRun() {
  const rows = state.rows;
  const last = rows.at(-1);
  let val;
  for (let i = rows.length - 1; i >= 0 && !val; i--) if (Number.isFinite(rows[i].val_loss)) val = rows[i];
  const total = state.job?.run_id === state.runId ? state.job.max_steps : null;
  const readout = (label, value, sub) => h('div', null, h('dt', null, label), h('dd', null, value, sub ? h('small', null, sub) : null));
  const measured = measuredMetrics();
  for (const metric of extraMetrics) {
    metric.figure.hidden = !measured.includes(metric);
    if (!metric.figure.hidden) metric.chart.update(rows);
  }
  $('#readouts').replaceChildren(
    readout('Step', last ? fmtInt(last.step) : '未取得', total ? `/ ${fmtInt(total)}` : ''),
    readout('Train loss', last ? fmtLoss(last.loss) : '未取得'),
    readout('Val loss', val ? fmtLoss(val.val_loss) : '未計測', val ? `step ${fmtInt(val.step)}` : ''),
    readout('Tokens / 秒', last ? fmtRate(last.tokens_per_second) : '未取得'),
    readout('VRAM 使用量', last ? fmtBytes(last.vram) : '未取得'),
    ...measured.map(({ key, label, format }) => {
      const row = rows.findLast((r) => Number.isFinite(r[key]));
      return readout(label, format(row[key]), row === last ? '' : `step ${fmtInt(row.step)}`);
    }),
  );
  for (const chart of charts) chart.update(rows);
  renderSamples();
  if ($('#table-details').open) renderTable();
  renderProgress();
}

function renderSamples() {
  const samples = state.rows.filter((r) => typeof r.sample === 'string');
  const key = `${state.runId}:${samples.length}:${samples.at(-1)?.step}:${samples.at(-1)?.sample}`;
  if (key === samplesKey) return;
  samplesKey = key;
  $('#samples').replaceChildren(...(samples.length
    ? samples.slice(-50).reverse().map((row) => h('li', null,
      h('p', { class: 'sample-meta' }, `step ${fmtInt(row.step)}`, h('br'), `val ${fmtLoss(row.val_loss)}`),
      h('p', { class: 'sample-text' }, row.sample || '(空の出力)'),
    ))
    : [h('li', { class: 'sample-empty' }, '生成サンプルは評価間隔 (eval_interval)ごとのチェックポイント保存時に追加されます。')]));
}

function renderTable() {
  const extra = measuredMetrics();
  const head = ['Step', 'Train loss', 'Val loss', '学習率', 'Tokens / 秒', 'VRAM 使用量', ...extra.map(({ label }) => label)];
  const table = $('#metric-table');
  if (!state.rows.length) {
    table.replaceChildren(h('p', { class: 'hint' }, '最初のステップを待っています'));
    return;
  }
  table.replaceChildren(h('table', { role: 'table' },
    h('thead', null, h('tr', { role: 'row' }, head.map((name) => h('th', { scope: 'col' }, name)))),
    h('tbody', { role: 'rowgroup' }, state.rows.slice(-100).reverse().map((r) => h('tr', { role: 'row' },
      [fmtInt(r.step), fmtLoss(r.loss), fmtLoss(r.val_loss), fmtLr(r.lr), fmtRate(r.tokens_per_second), fmtBytes(r.vram),
        ...extra.map(({ key, format }) => Number.isFinite(r[key]) ? format(r[key]) : '未計測')]
        .map((cell, i) => h('td', { role: 'cell', 'data-label': head[i] }, cell)),
    ))),
  ));
}

function ingest(row) {
  const rows = state.rows;
  let low = 0;
  let high = rows.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (rows[mid].step < row.step) low = mid + 1;
    else high = mid;
  }
  const old = rows[low];
  if (old) {
    // SSE は接続のたびに先頭から再送する。同じ行は無視し、再開で書き直された行は以降を差し替える。
    if (Object.keys(old).length === Object.keys(row).length && Object.keys(row).every((key) => old[key] === row[key])) return;
    rows.length = low;
  }
  rows.push(row);
  scheduleRender();
}

function setLive(kind, text) {
  const live = $('#live');
  live.dataset.state = kind;
  if (live.textContent !== text) live.textContent = text;
}

function closeStream() {
  state.stream?.close();
  state.stream = null;
}

function openStream(runId) {
  closeStream();
  const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
  state.stream = source;
  source.onopen = () => { if (source === state.stream) setLive('live', 'ライブ更新中'); };
  source.addEventListener('metric', (event) => {
    if (source === state.stream) ingest(JSON.parse(event.data));
  });
  source.onerror = () => {
    if (source !== state.stream) return;
    if (source.readyState === EventSource.CLOSED) setLive('error', 'ライブ更新が停止しました。更新ボタンで再接続できます');
    else setLive('idle', '再接続中');
  };
}

async function selectRun(runId) {
  const seq = ++state.runSeq;
  closeStream();
  if (state.runId !== runId) state.rows = [];
  state.runId = runId;
  store.set('slm-run', runId);
  $('#run-select').value = runId;
  $('#run-empty').hidden = true;
  $('#run-view').hidden = false;
  setLive('idle', '読み込み中');
  scheduleRender();
  try {
    const rows = await api(`/api/runs/${encodeURIComponent(runId)}/metrics`);
    if (seq !== state.runSeq) return;
    state.rows = rows;
    scheduleRender();
    openStream(runId);
  } catch (error) {
    if (seq !== state.runSeq) return;
    setLive('error', '読み込みに失敗しました');
    $('#run-view').hidden = true;
    $('#run-empty').hidden = false;
    $('#run-empty').replaceChildren(errorNotice(error, {
      actions: h('button', { type: 'button', class: 'btn btn-small', onclick: () => selectRun(runId) }, icon('refresh'), '再試行'),
    }));
  }
}

function showNoRuns() {
  closeStream();
  state.runSeq++;
  state.runId = null;
  state.rows = [];
  setLive('idle', '未接続');
  $('#run-view').hidden = true;
  const box = $('#run-empty');
  box.hidden = false;
  if ($('.empty', box)) return;
  box.replaceChildren(emptyState('まだ Run がありません', 'ガイドから画面操作で学習を始められます。コマンドを使う場合は studio/ で次の順に実行します。', {
    commands: [CMD.data, CMD.tokenizer, CMD.pretrain],
    actions: [
      h('button', { class: 'btn btn-primary', onclick: () => selectTab('guide', true) }, '0から構築ガイドを見る'),
      h('button', { type: 'button', class: 'btn to-form', onclick: () => {
        $('#job-form').scrollIntoView({ block: 'nearest' });
        $('#f-run_id').focus();
      } }, icon('play'), '起動フォームへ'),
    ],
  }));
}

let summaries = [];
let summaryRevision = 0;
let cloneConfig = null;
const RUN_COMPARE_LIMIT = 4;
const compareIds = new Set();
const compareCache = new Map();
const compareRequests = new Map();
const compareFailed = new Set();
const compareMetrics = {
  loss: { name: 'Train Loss', format: fmtLoss },
  val_loss: { name: 'Val Loss', format: fmtLoss },
  lr: { name: '学習率', format: fmtLr, fromZero: true },
  tokens_per_second: { name: '学習速度', format: (n) => Number.isFinite(n) ? `${fmtRate(n)} tok/s` : '未計測', fromZero: true },
  vram: { name: 'VRAM', format: (n) => Number.isFinite(n) ? fmtBytes(n) : '未計測', fromZero: true },
};
const compareHint = '2 件以上チェックすると重ね合わせ比較できます。1 件でもプレビューできます。';
let compareMetric = 'loss';
const compareOverlapNote = h('span');
function showCompareOverlap(overlap) {
  compareOverlapNote.textContent = overlap
    ? ' 重なっている点や近い系列があります。ホバーまたは左右の矢印キーで全系列の値を確認できます。' : '';
}
let compareChart;

function measuredValue(row, metric) {
  const value = row[metric];
  if (Number.isFinite(value) && (!compareMetrics[metric].fromZero || value >= 0)) return value;
}

function combineRunMetrics(runs, metric) {
  const byStep = new Map();
  const series = runs.map(({ id, rows }, index) => {
    let lastStep = -1;
    let latest;
    let stepCount = 0;
    for (const row of rows ?? []) {
      const step = row?.step;
      if (!Number.isSafeInteger(step) || step < 0) continue;
      if (!byStep.has(step)) byStep.set(step, { step });
      const value = measuredValue(row, metric);
      if (value === undefined) continue;
      const point = byStep.get(step);
      if (!(index in point)) stepCount++;
      point[index] = value;
      if (step >= lastStep) {
        lastStep = step;
        latest = value;
      }
    }
    return { key: index, label: id, tone: `run-${index}`, latest, stepCount };
  });
  return { rows: [...byStep.values()].sort((a, b) => a.step - b.step), series };
}

const metricsVersion = (row) => row.has_metrics ? `${row.step}/${row.mtime_ms}` : null;
const canCompare = (row) => row.config || (row.has_metrics && row.step > 0);

function syncRunCompareControls() {
  for (const input of $$('#run-summary input[data-compare-run]')) {
    input.checked = compareIds.has(input.dataset.compareRun);
    input.disabled = input.dataset.eligible === 'false' || (!input.checked && compareIds.size >= RUN_COMPARE_LIMIT);
    if (input.dataset.eligible === 'true' && input.disabled) input.setAttribute('aria-describedby', 'run-compare-status');
    else input.removeAttribute('aria-describedby');
  }
  $('#run-compare-clear').disabled = !compareIds.size;
}

let diffOnly = false;
const configFields = [
  ['kind'], ['preset', ['pretrain', 'sft']], ['batch_size'], ['grad_accum'], ['lr'], ['warmup'],
  ['max_steps'], ['grad_clip'], ['eval_interval'], ['seed'], ['compile'],
  ...['source', 'source_which'].map((key) => [key, ['sft', 'dpo', 'grpo']]),
  ...['reference', 'reference_which'].map((key) => [key, ['dpo', 'grpo']]),
  ['dataset', ['sft', 'dpo', 'grpo', 'hf-sft']], ['beta', ['dpo']],
  ...['group_size', 'max_new_tokens', 'clip_eps', 'kl_beta', 'policy_updates'].map((key) => [key, ['grpo']]),
  ['model', ['hf-sft']], ['max_length', ['hf-sft']],
  ...['rank', 'alpha', 'dropout', 'targets'].map((key) => ['lora.' + key, ['sft', 'hf-sft']]),
];

function configCell({ kind, config }, key, kinds) {
  if (kinds && kind && !kinds.includes(kind)) return { state: 'na', text: '対象外' };
  let value = key === 'kind' ? kind : config?.[key];
  if (key.startsWith('lora.')) {
    const lora = kind === 'hf-sft' ? config : config?.lora;
    value = lora === null ? null : lora?.[key.slice(5)];
  }
  if (value === undefined || (key === 'kind' && !value)) return { state: 'unknown', text: '不明' };
  if (value === null) return { state: 'unset', value, text: '未設定' };
  return { state: 'known', value, text: Array.isArray(value) ? JSON.stringify(value) : String(value) };
}

function configComparison() {
  const selected = [...compareIds].map((id) => summaries.find((row) => row.run_id === id)).filter(Boolean);
  const columns = selected.map(({ run_id, config_source, warnings }) => ({
    run_id, config_source, warnings, label: run_id + (config_source === 'adapter/studio.json' ? '（モデル以外は既定値）' : ''),
  }));
  const diff_only = selected.length > 1 && diffOnly;
  const rows = [];
  for (const [key, kinds] of configFields) {
    if (kinds && !selected.some(({ kind }) => kinds.includes(kind))) continue;
    const cells = selected.map((row) => configCell(row, key, kinds));
    const applicable = cells.filter((cell) => cell.state !== 'na');
    const values = applicable.filter((cell) => cell.state !== 'unknown');
    const different = new Set(values.map((cell) => JSON.stringify(cell.value))).size > 1;
    const insufficient = !different && applicable.length > 1 && values.length < applicable.length;
    if (!diff_only || different) rows.push({ key, cells, different, insufficient });
  }
  return { columns, rows, diff_only };
}

function configTable({ columns, rows }) {
  return [['項目', '判定', ...columns.map((column) => column.label)],
    ...rows.map(({ key, cells, different, insufficient }) => {
      const canCompareField = cells.filter((cell) => cell.state !== 'na').length > 1;
      const verdict = different ? '差分' : insufficient ? '比較情報不足' : canCompareField ? '一致' : '';
      return [key === 'kind' ? '方式' : key, verdict, ...cells.map((cell) => cell.text)];
    })];
}

function renderConfigComparison() {
  const section = $('#config-comparison');
  section.hidden = !compareIds.size;
  if (compareIds.size < 2) diffOnly = false;
  const filter = $('#config-diff');
  filter.disabled = compareIds.size < 2;
  filter.setAttribute('aria-pressed', String(diffOnly));
  const comparison = configComparison();
  const [head, ...rows] = configTable(comparison);
  const region = $('#config-table');
  if (!rows.length) {
    region.textContent = '比較できる設定に差分はありません。';
    return;
  }
  const body = rows.map(([key, verdict, ...values], i) => {
    const different = comparison.rows[i].different;
    return h('tr', { class: different ? 'different' : null },
      h('th', { scope: 'row' }, key),
      h('td', null, different ? h('span', { class: 'config-diff-badge' }, verdict) : verdict),
      values.map((v) => h('td', null, v)));
  });
  region.replaceChildren(
    h('p', { class: 'hint config-scroll-hint' }, '横にスクロールして全 Run を比較できます'),
    h('table', null,
      h('thead', null, h('tr', null, head.map((label) => h('th', { scope: 'col' }, label)))),
      h('tbody', null, body)));
}

function runReport() {
  const runs = [];
  for (const id of compareIds) {
    const summary = summaries.find((row) => row.run_id === id);
    if (!summary) continue;
    const history = compareCache.get(id)?.rows ?? [];
    function stats(metric) {
      let best = null;
      let latest = null;
      let step = -1;
      for (const row of history) {
        if (!Number.isSafeInteger(row?.step) || row.step < 0) continue;
        const value = measuredValue(row, metric);
        if (value === undefined) continue;
        if (best === null || value < best) best = value;
        if (row.step >= step) {
          step = row.step;
          latest = value;
        }
      }
      if (latest === null && !compareMetrics[metric].fromZero) latest = summary[metric] ?? null;
      return { best, latest };
    }
    const config = summary.config;
    const keys = ['preset', 'source', 'batch_size', 'grad_accum', 'lr', 'max_steps', 'seed'];
    const settings = keys.filter((key) => config?.[key] != null).map((key) => [key, config[key]]);
    if (config?.lora) settings.push(['lora_rank', config.lora.rank]);
    runs.push({
      run_id: id, kind: summary.kind ?? null, steps: summary.step,
      train_loss: stats('loss'), val_loss: stats('val_loss'),
      tokens_per_second: summary.tokens_per_second ?? null,
      config: Object.fromEntries(settings),
      metrics_failed: compareFailed.has(id),
      latest_metrics: Object.fromEntries(['lr', 'tokens_per_second', 'vram'].map((key) =>
        [key, stats(key).latest])),
    });
  }
  return { exported_at: new Date().toISOString(), runs, selected_metric: compareMetric, config_comparison: configComparison() };
}

function runMarkdown({ exported_at, runs, selected_metric, config_comparison }) {
  const table = markdownTable([
    ['Run ID', '種別', 'Steps', 'Train 最小', 'Train 最新', 'Val 最小', 'Val 最新', 'Tokens/s', '設定', '最新学習率', '最新学習速度', '最新 VRAM'],
    ...runs.map((run) => [
      run.run_id, run.kind ?? '不明', run.steps ?? '-', fmtLoss(run.train_loss.best), fmtLoss(run.train_loss.latest),
      fmtLoss(run.val_loss.best), fmtLoss(run.val_loss.latest), fmtRate(run.tokens_per_second),
      Object.entries(run.config).map(([key, value]) => `${key}=${value}`).join(', ') || '不明',
      ...Object.entries(run.latest_metrics).map(([key, value]) => run.metrics_failed ? '取得失敗' : compareMetrics[key].format(value)),
    ]),
  ]);
  return `## Run 比較レポート\n\n出力日時 ${exported_at} · ${compareMetrics[selected_metric].name}\n\n${table}\n\n### 学習設定${config_comparison.diff_only ? "（差分のみ）" : ""}\n\n${markdownTable(configTable(config_comparison))}`;
}

function bindRunReport() {
  const status = $('#run-report-status');
  $('#run-report-copy').addEventListener('click', async () => {
    const text = runMarkdown(runReport());
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = 'Markdown をコピーしました。';
    } catch {
      const field = h('textarea', { readonly: true, rows: 4, 'aria-label': '比較レポート (Markdown)' }, text);
      status.replaceChildren('選択した内容を手動でコピーしてください。', field);
      field.focus();
      field.select();
    }
  });
  $('#run-report-download').addEventListener('click', () => {
    try {
      downloadText(JSON.stringify(runReport(), null, 2), 'application/json', 'studio-run-comparison.json');
      status.textContent = 'JSON のダウンロードを開始しました。';
    } catch {
      status.textContent = 'JSON をダウンロードできませんでした。';
    }
  });
}

function renderRunComparison() {
  const { rows, series } = combineRunMetrics([...compareIds].map((id) =>
    ({ id, rows: compareCache.get(id)?.rows })), compareMetric);
  const count = compareIds.size;
  const atLimit = count >= RUN_COMPARE_LIMIT;
  const loading = compareRequests.size > 0;
  const disabled = loading || !summaries.some((row) => compareIds.has(row.run_id));
  $('#run-report-copy').disabled = $('#run-report-download').disabled = disabled;
  if (!count) $('#run-report-status').textContent = '';
  const status = $('#run-compare-status');
  status.textContent = [
    count ? `${count} / ${RUN_COMPARE_LIMIT} 件を選択中。` : '',
    count < 2 ? compareHint : '',
    atLimit ? '上限の 4 件に達しました。別の Run を選ぶには、選択を 1 件解除してください。' : '',
    loading ? '計測履歴を読み込み中…' : '',
    compareFailed.size ? `取得できなかった Run は ${[...compareFailed].join('、')} です。「Run 一覧を更新」で再試行できます。` : '',
  ].filter(Boolean).join(' ');
  status.append(compareOverlapNote);
  showCompareOverlap(false);
  for (const button of $$('[data-compare-metric]')) {
    button.setAttribute('aria-pressed', String(button.dataset.compareMetric === compareMetric));
  }
  const legend = $('#run-compare-legend');
  const plot = $('#run-compare-plot');
  renderConfigComparison();
  plot.setAttribute('aria-busy', String(loading));
  const metric = compareMetrics[compareMetric];
  plot.hidden = legend.hidden = !count || (loading && !rows.length);
  const items = series.map(({ label, tone, latest, stepCount }) => {
    const stats = compareFailed.has(label) ? '取得失敗' : compareRequests.has(label) ? '取得中'
      : `最新 ${metric.format(latest)} · ${fmtInt(stepCount)} ステップ`;
    return h('li', null, seriesKey(tone), h('span', { class: 'run-compare-label' },
      h('strong', { title: label }, label), h('span', { class: 'run-compare-stats' }, stats)));
  });
  legend.replaceChildren(...items);
  compareChart.update(rows, { ...metric, series });
}

function refreshRunComparison() {
  const versions = new Map(summaries.map((row) => [row.run_id, metricsVersion(row)]));
  for (const [id, request] of compareRequests) {
    if (compareIds.has(id) && request.sig === versions.get(id)) continue;
    compareRequests.delete(id);
    request.controller.abort();
  }
  compareFailed.clear();
  for (const id of compareIds) {
    const sig = versions.get(id);
    if (!sig || compareCache.get(id)?.version === sig || compareRequests.has(id)) continue;
    const request = { controller: new AbortController(), sig };
    compareRequests.set(id, request);
    fetchRunComparison(id, request);
  }
  syncRunCompareControls();
  renderRunComparison();
}

async function fetchRunComparison(id, request) {
  try {
    const rows = await api(`/api/runs/${encodeURIComponent(id)}/metrics`, { signal: request.controller.signal });
    if (!Array.isArray(rows)) throw new Error('計測履歴の形式が不正です');
    if (compareRequests.get(id) === request) compareCache.set(id, { version: request.sig, rows });
  } catch {
    if (compareRequests.get(id) === request) compareFailed.add(id);
  } finally {
    if (compareRequests.get(id) === request) {
      compareRequests.delete(id);
      renderRunComparison();
    }
  }
}

function compareCheckbox(row) {
  const id = row.run_id;
  return h('input', {
    type: 'checkbox', class: 'run-compare-check', 'aria-label': `${id} を比較`,
    'data-compare-run': id, 'data-eligible': String(Boolean(canCompare(row))),
    onchange: (event) => {
      if (event.target.checked && compareIds.size < RUN_COMPARE_LIMIT) compareIds.add(id);
      else compareIds.delete(id);
      refreshRunComparison();
    },
  });
}

async function refreshSummary() {
  const revision = ++summaryRevision;
  const box = $('#run-summary');
  box.setAttribute('aria-busy', 'true');
  try {
    const rows = await api('/api/runs/summary');
    if (revision !== summaryRevision) return;
    if (!Array.isArray(rows)) throw new Error('一覧の形式が不正です');
    if (box.firstElementChild && JSON.stringify(rows) === JSON.stringify(summaries)) return;
    const focused = document.activeElement;
    const activeId = focused.closest('#run-summary tr')?.dataset.run;
    const activeAction = activeId && (focused.getAttribute('aria-label') || focused.textContent);
    const before = new Map(summaries.map((row) => [row.run_id, metricsVersion(row)]));
    const after = new Map(rows.map((row) => [row.run_id, metricsVersion(row)]));
    summaries = rows;
    let compareChanged = false;
    for (const id of compareCache.keys()) {
      if (compareCache.get(id).version !== after.get(id)) compareCache.delete(id);
    }
    for (const id of compareIds) {
      if (!after.has(id)) compareIds.delete(id);
      if (before.get(id) !== after.get(id)) compareChanged = true;
    }
    if (compareChanged) refreshRunComparison();
    else if (compareIds.size) renderConfigComparison();
    if (!rows.length) {
      box.textContent = '比較できる Run はありません。';
      return;
    }
    const labels = ['Run ID', '種別', '状態', 'Step', 'Loss', '検証 Loss', '検証報酬', 'Tokens / 秒', '操作'];
    const button = (label, disabled, onclick) => h('button', {
      type: 'button', class: 'btn btn-small', disabled, onclick,
    }, label);
    const table = h('table', { id: 'runs-table', 'aria-labelledby': 'run-summary-title' },
      h('thead', null, h('tr', null, labels.map((label) => h('th', { scope: 'col' }, label)))),
      h('tbody', null, rows.map((row) => {
        const id = row.run_id;
        const actions = h('div', { class: 'run-actions' },
          button('表示', !row.has_metrics, () => {
            selectRun(id);
            $('#run-select').focus();
            $('#run-select').scrollIntoView({ block: 'center' });
          }),
          button('設定コピー', !row.config, () => copyRun(row)),
          deleteButton('runs', id));
        const cells = [
          h('div', { class: 'run-compare-name' }, compareCheckbox(row),
            h('div', null, id, (row.warnings ?? []).map((warning) => h('p', { class: 'hint' }, warning)))),
          row.config?.lora ? 'LoRA' : row.kind?.toUpperCase() ?? '不明',
          STATUS[row.status]?.[1] ?? '不明', row.step ?? '未計測',
          fmtLoss(row.loss), fmtLoss(row.val_loss), fmtLoss(row.val_reward),
          fmtRate(row.tokens_per_second), actions,
        ];
        return h('tr', { 'data-run': id }, cells.map((value, i) => h('td', { 'data-label': labels[i] }, value)));
      })));
    box.replaceChildren(table);
    syncRunCompareControls();
    if (activeId) {
      const replacement = $$('tr :is(button, input)', table).find((control) =>
        control.closest('tr').dataset.run === activeId
        && (control.getAttribute('aria-label') || control.textContent) === activeAction && !control.disabled);
      (replacement ?? $('#runs-refresh')).focus({ preventScroll: true });
    }
  } catch {
    if (revision === summaryRevision) box.textContent = 'Run の比較情報を取得できません。一覧を更新してください。';
  } finally {
    if (revision === summaryRevision) box.setAttribute('aria-busy', 'false');
  }
}

function clearClone() {
  cloneConfig = null;
  $('#clone-note').hidden = true;
  $('#clone-note').textContent = '';
  $('#job-form').elements.resume.disabled = false;
}

function copyRun({ run_id, kind, config, config_source }) {
  const form = $('#job-form');
  form.reset();
  for (const input of $$('[data-dirty]', form)) delete input.dataset.dirty;
  cloneConfig = config;
  form.elements.kind.value = kind;
  form.elements.lora.checked = Boolean(config.lora);
  syncJobKind(false);
  const fields = { ...config, ...config.lora, run_id: nextRunId(run_id), resume: false };
  for (const [name, value] of Object.entries(fields)) {
    const input = form.elements[name];
    if (!input || name === 'lora' || value == null) continue;
    if (input.type === 'checkbox') input.checked = value;
    else input.value = value;
    if (input.dataset) input.dataset.dirty = '1';
  }
  form.elements.resume.disabled = true;
  const note = $('#clone-note');
  note.hidden = false;
  note.textContent = run_id + ' の設定をコピーしました。新しい Run として開始します。'
    + (config_source === 'adapter/studio.json' ? 'モデル以外は既定値です。' : '');
  renderJobMethod();
  $('#f-run_id').focus();
  $('#f-run_id').select();
}

function deleteButton(type, name) {
  return h('button', { type: 'button', class: 'btn btn-danger btn-small',
    onclick: () => confirmDeletion(type, name) }, '削除');
}

let deletionSession = 0;

function confirmDeletion(type, name) {
  const session = ++deletionSession;
  const run = type === 'runs';
  const dialog = $('#delete-dialog');
  const cancel = $('#delete-cancel');
  const submit = $('#delete-confirm');
  const error = $('#delete-error');
  const refresh = $(run ? '#runs-refresh' : '#export-refresh');
  const origin = document.activeElement;
  $('#delete-title').textContent = (run ? 'Run' : 'Export') + ' を削除しますか？';
  $('#delete-name').textContent = type + '/' + name + '/';
  $('#delete-scope').textContent = run
    ? '設定・計測履歴・チェックポイント・アダプターをすべて削除します。他の Run（LoRA アダプター等）が参照している場合は読み込み・マージができなくなります。書き出し済みモデルは残りますが、元の FP32 との比較はできなくなります。'
    : 'この書き出し先のファイルをすべて削除します。元の Run は残ります。';
  error.textContent = '';
  submit.disabled = cancel.disabled = false;
  submit.textContent = '削除する';
  dialog.oncancel = (event) => { if (submit.disabled) event.preventDefault(); };
  dialog.onclick = (event) => {
    if (event.target === dialog && !submit.disabled) dialog.close();
  };
  dialog.onclose = () => { if (!dialog.open && !origin.isConnected) refresh.focus(); };
  cancel.onclick = () => dialog.close();
  submit.onclick = async () => {
    if (submit.disabled || !dialog.open) return;
    submit.disabled = cancel.disabled = true;
    submit.textContent = '削除中';
    error.textContent = '';
    try {
      await api('/api/' + type + '/' + encodeURIComponent(name), { method: 'DELETE' });
      if (run) {
        compareCache.delete(name);
        if (compareIds.delete(name)) refreshRunComparison();
      }
      if (run && state.runId === name) showNoRuns();
      if (run && state.job?.run_id === name) dismissJob();
      await Promise.all([refreshRuns(), refreshModels()]);
      if (session !== deletionSession || !dialog.open) return;
      dialog.close();
      refresh.focus();
    } catch (err) {
      if (session !== deletionSession || !dialog.open) return;
      error.textContent = err.status === 409 ? '処理中です。終了後にもう一度お試しください。'
        : '削除できませんでした。' + err.message;
      if (err.status !== 409) await Promise.all([refreshRuns(), refreshModels()]);
    } finally {
      if (session === deletionSession && dialog.open) {
        submit.disabled = cancel.disabled = false;
        submit.textContent = '削除する';
        cancel.focus();
      }
    }
  };
  dialog.showModal();
  cancel.focus();
}

let runsRevision = 0;
let runsStatus = 'loading';

async function refreshRuns() {
  const summary = refreshSummary();
  const revision = ++runsRevision;
  runsStatus = 'loading';
  syncGuideCourseControls();
  let runs;
  try {
    runs = await api('/api/runs');
    await summary;
  } catch (error) {
    if (revision !== runsRevision) return state.runs;
    runsStatus = 'error';
    syncGuideCourseControls();
    if (!state.runId) {
      $('#run-empty').hidden = false;
      $('#run-empty').replaceChildren(errorNotice(error));
    }
    return state.runs;
  }
  if (revision !== runsRevision) return state.runs;
  runsStatus = 'ready';
  const changed = runs.join('\n') !== state.runs.join('\n');
  state.runs = runs;
  const select = $('#run-select');
  if (changed || !select.options.length) {
    select.replaceChildren(...(runs.length ? runs.map((id) => h('option', { value: id }, id)) : [h('option', { value: '' }, 'Run なし')]));
    select.disabled = !runs.length;

  }
  if (!runs.length) showNoRuns();
  else if (!runs.includes(state.runId)) {
    const saved = store.get('slm-run');
    selectRun(runs.includes(saved) ? saved : runs.at(-1));
  } else select.value = state.runId;
  syncGuideCourseControls();
  return runs;
}

/* ---------- ジョブ ---------- */

const STATUS = {
  running: ['refresh', '実行中'],
  stopping: ['stop', '停止を要求しました'],
  completed: ['check', '完了'],
  stopped: ['stop', '停止しました'],
  failed: ['x', '失敗'],
  lost: ['alert', '状態不明'],
};

function saveJob() {
  const job = state.job;
  store.set('slm-job', job && job.status === 'running' ? JSON.stringify(job) : null);
}

function renderJob() {
  const job = state.job;
  if (currentTab() === 'guide') syncGuideControls();
  const box = $('#job');
  box.hidden = !job;
  if (!job) {
    box.replaceChildren();
    delete box.dataset.key;
    return;
  }
  const shown = job.status === 'running' && job.stopping ? 'stopping' : job.status;
  const key = `${job.job_id}:${shown}`;
  if (box.dataset.key === key) return renderProgress();
  box.dataset.key = key;
  const [mark, label] = STATUS[shown] ?? STATUS.lost;
  const action = job.status === 'running'
    ? h('button', { type: 'button', class: 'btn btn-danger btn-small', disabled: job.stopping, onclick: stopJob }, icon('stop'), '停止')
    : h('button', { type: 'button', class: 'btn btn-small', onclick: dismissJob }, '閉じる');
  box.replaceChildren(
    h('div', { class: 'job-head' },
      h('span', { class: 'status', 'data-status': shown }, icon(mark), label),
      h('span', { class: 'job-name', title: job.job_id }, `${job.kind} / ${job.run_id} / job ${job.job_id.slice(0, 8)}`),
      action,
    ),
    h('div', { class: 'progress', role: 'progressbar', 'aria-label': '学習の進捗', 'aria-valuemin': '0', 'aria-valuemax': String(job.max_steps) }, h('i')),
  );
  if (job.status === 'failed') box.append(notice(advise(undefined, job.error ?? '原因が返されませんでした')));
  if (job.status === 'lost') box.append(notice({ title: 'ジョブが見つかりません (404)', text: 'サーバーが再起動されたため状態を確認できません。Run の一覧で学習結果を確認してください。' }));
  announce(`学習ジョブ ${job.run_id}: ${label}`);
  renderProgress();
}

function renderProgress() {
  const job = state.job;
  const bar = $('#job .progress');
  if (!job || !bar) return;
  bar.hidden = job.run_id !== state.runId;
  const step = Math.min(job.max_steps, state.rows.at(-1)?.step ?? 0);
  if (job.kind === 'pretrain') {
    const progress = job.run_id === state.runId ? ` · ${step} / ${job.max_steps} steps` : '';
    $('#guide-progress').textContent = `${job.run_id} · ${(STATUS[job.status] ?? STATUS.lost)[1]}${progress} ${job.error ?? ''}`;
  }
  bar.setAttribute('aria-valuenow', String(step));
  bar.firstChild.style.transform = `scaleX(${step / job.max_steps})`;
}

function dismissJob() {
  state.job = null;
  saveJob();
  renderJob();
}

async function stopJob() {
  const job = state.job;
  if (!job || job.status !== 'running') return;
  job.stopping = true;
  renderJob();
  try {
    await api(`/api/jobs/${encodeURIComponent(job.job_id)}/stop`, { method: 'POST' });
  } catch (error) {
    if (state.job !== job || job.status !== 'running') return;
    job.stopping = false;
    $('#job-error').replaceChildren(errorNotice(error));
    renderJob();
  }
}

let ticks = 0;
async function pollJob() {
  clearTimeout(state.pollTimer);
  const job = state.job;
  if (!job || job.status !== 'running') return;
  try {
    const result = await api(`/api/jobs/${encodeURIComponent(job.job_id)}`);
    if (state.job !== job) return;
    Object.assign(job, result);
  } catch (error) {
    if (state.job !== job) return;
    if (error.status === 404) {
      job.status = 'lost';
      saveJob();
      renderJob();
    } else state.pollTimer = setTimeout(pollJob, 3000);
    return;
  }
  saveJob();
  renderJob();
  const runs = await refreshRuns();
  if (state.job !== job) return;
  // metrics.jsonl ができるまで Run は一覧に現れないので、現れた時点で追跡を始める。
  if (!job.attached && job.status !== 'failed' && runs.includes(job.run_id)) {
    job.attached = true;
    saveJob();
    selectRun(job.run_id);
  }
  if (job.status === 'running') {
    if (++ticks % 8 === 0) refreshCheckpoints();
    state.pollTimer = setTimeout(pollJob, 1500);
    return;
  }
  if (job.status !== 'failed' && state.runId === job.run_id) selectRun(job.run_id);
  if (['guide', 'training'].includes(currentTab())) refreshGuide();
  else refreshCheckpoints();
}

function renderPresetCards() {
  const grid = $('#preset-grid');
  const current = $('input[name="preset"]:checked', grid)?.value ?? 'nano';
  grid.replaceChildren(...Object.keys(FALLBACK_PRESETS).map((name) => {
    const config = presetConfig(name);
    return h('label', { class: 'preset' },
      h('input', { type: 'radio', name: 'preset', value: name, checked: name === current }),
      h('span', null, h('b', null, name), h('small', null, `${fmtCount(breakdown(config).total)} / ctx ${fmtInt(config.context_len)}`)),
    );
  }));
}

function jobKind() {
  return $('input[name="kind"]:checked').value;
}

function syncJobKind(updateMethod = true) {
  const kind = jobKind();
  const preference = kind === 'dpo' || kind === 'grpo';
  for (const el of $$('.job-form [data-for]')) el.hidden = !el.dataset.for.split(' ').includes(kind);
  if (kind === 'sft' && !posttrainModels.pending) refreshAdapterSummary();
  $('#lora-fields').hidden = !(kind === 'hf-sft' || (kind === 'sft' && $('#job-form').elements.lora.checked));
  const defaults = {
    run_id: kind, source: preference ? 'sft' : 'pretrain',
    dataset: `data/${preference ? kind : 'sft'}-demo.jsonl`,
    max_steps: kind === 'pretrain' ? '300' : '50',
    lr: kind === 'pretrain' ? '3e-4' : preference ? '5e-6' : '5e-5',
  };
  for (const [name, value] of Object.entries(defaults)) {
    const input = $(`#f-${name}`);
    if (!input.dataset.dirty) input.value = value;
  }
  clearFormErrors();
  if (updateMethod) renderJobMethod();
}

function clearFormErrors(scope = 'job') {
  $(`#${scope}-error`).replaceChildren();
  for (const input of $$(`#${scope}-form [aria-invalid]`)) input.removeAttribute('aria-invalid');
  for (const el of $$(`#${scope}-form .error`)) el.textContent = '';
}

function showFieldErrors(errors) {
  let first = null;
  for (const [field, message] of Object.entries(errors)) {
    const name = field.replace(/^lora\./, '');
    const input = document.getElementById(`f-${name}`);
    if (!input || input.closest('[hidden]')) continue;
    input.setAttribute('aria-invalid', 'true');
    input.setAttribute('aria-describedby', `e-${name}`);
    $(`#e-${name}`).textContent = message;
    if (input.closest('details')) input.closest('details').open = true;
    first ??= input;
  }
  first?.focus();
  return first;
}

function readJobForm() {
  const form = $('#job-form');
  const kind = jobKind();
  const errors = {};
  const text = (name) => form.elements[name].value.trim();
  const number = (name, valid, message) => {
    const raw = text(name);
    const value = Number(raw);
    if (raw === '' || !Number.isFinite(value) || !valid(value)) errors[name] = message;
    return value;
  };
  const atLeast = (name, min) => number(name, (v) => Number.isSafeInteger(v) && v >= min, `${min} 以上の整数を入力してください`);
  const positive = (name) => number(name, (v) => v > 0, '0 より大きい数値を入力してください');
  const runId = (name) => {
    const value = text(name);
    if (!RUN_ID.test(value)) errors[name] = '半角英数字と _ - のみ、80 文字以内で入力してください';
    return value;
  };

  const body = {
    run_id: runId('run_id'),
    batch_size: atLeast('batch_size', 1),
    max_steps: atLeast('max_steps', 1),
    warmup: atLeast('warmup', 0),
    lr: positive('lr'),
    grad_accum: atLeast('grad_accum', 1),
    grad_clip: positive('grad_clip'),
    eval_interval: atLeast('eval_interval', 1),
    seed: number('seed', Number.isSafeInteger, '整数を入力してください'),
    compile: form.elements.compile.checked,
  };
  if (kind !== 'hf-sft') body.resume = form.elements.resume.checked;
  if (kind === 'pretrain') body.preset = $('input[name="preset"]:checked').value;
  else {
    body.dataset = text('dataset');
    if (!body.dataset.endsWith('.jsonl')) errors.dataset = 'data/ 内の .jsonl ファイルを指定してください';
    if (kind === 'hf-sft') {
      body.model = text('model');
      if (!body.model) errors.model = 'data/hf-models/ 内のフォルダーを指定してください';
      body.max_length = atLeast('max_length', 1);
    } else {
      body.source = runId('source');
      body.source_which = text('source_which');
    }
    if (kind === 'hf-sft' || (kind === 'sft' && form.elements.lora.checked)) {
      const settings = {
        rank: atLeast('rank', 1), alpha: positive('alpha'),
        dropout: number('dropout', (v) => v >= 0 && v < 1, '0 以上 1 未満で入力してください'),
      };
      if (kind === 'sft') body.lora = settings;
      else Object.assign(body, settings);
    }
    if (kind === 'dpo' || kind === 'grpo') {
      if (text('reference')) body.reference = runId('reference');
      if (text('reference_which')) body.reference_which = text('reference_which');
    }
    if (kind === 'dpo') body.beta = positive('beta');
    if (kind === 'grpo') {
      body.group_size = atLeast('group_size', 2);
      if (body.group_size > 8) errors.group_size = '2〜8 の整数を入力してください';
      body.max_new_tokens = atLeast('max_new_tokens', 1);
      if (body.max_new_tokens > 128) errors.max_new_tokens = '1〜128 の整数を入力してください';
      body.kl_beta = number('kl_beta', (v) => v >= 0, '0 以上で入力してください');
      body.clip_eps = number('clip_eps', (v) => v > 0 && v < 1, '0 より大きく 1 未満で入力してください');
      body.policy_updates = atLeast('policy_updates', 1);
    }
  }
  if (cloneConfig) {
    body.resume = false;
    if (kind === 'sft') {
      body.preset = cloneConfig.preset;
      if (body.lora && cloneConfig.lora) body.lora.targets = cloneConfig.lora.targets;
    }
    if (kind === 'hf-sft') body.targets = cloneConfig.targets;
  }
  return { kind, body, errors };
}

async function startTraining(kind, body, clone = null) {
  const result = await api(`/api/jobs/${kind}${clone ? '?fresh=true' : ''}`, { body });
  if (clone && clone === cloneConfig) clearClone();
  state.job = { ...result, kind, max_steps: body.max_steps, attached: false };
  saveJob();
  renderJob();
  if (result.status === 'running') pollJob();
  else {
    await refreshRuns();
    await refreshCheckpoints();
  }
}

async function submitJob(event) {
  event.preventDefault();
  clearFormErrors();
  const { kind, body, errors } = readJobForm();
  if (Object.keys(errors).length) return showFieldErrors(errors);
  const button = $('#job-submit');
  button.disabled = true;
  button.setAttribute('aria-busy', 'true');
  $('span', button).textContent = '起動中';
  try {
    await startTraining(kind, body, cloneConfig);
    $('#job').scrollIntoView({ block: 'nearest' });
  } catch (error) {
    if (error.status === 409 && error.message.includes('run already exists')) {
      return showFieldErrors({ run_id: '使用中の Run ID です。別の ID を入力してください。' });
    }
    const fields = error.fields ?? {};
    if (error.status === 422 && !Object.keys(fields).length) {
      if (error.message.includes('hf-models')) fields.model = error.message;
      else if (error.message.includes('data/')) fields.dataset = error.message;
    }
    const first = showFieldErrors(fields);
    const running = error.status === 409 && state.job?.status === 'running';
    $('#job-error').replaceChildren(errorNotice(error, {
      actions: running ? h('button', { type: 'button', class: 'btn btn-danger btn-small', onclick: stopJob }, icon('stop'), '実行中の学習を停止') : [],
    }));
    if (!first) $('#job-error').focus();
  } finally {
    button.disabled = false;
    button.removeAttribute('aria-busy');
    $('span', button).textContent = '学習を開始';
  }
}

let adapterRevision = 0;

async function refreshAdapterSummary() {
  const revision = ++adapterRevision;
  const box = $('#adapter-summary');
  if ($('#adapter-comparison').hidden) return;
  if (posttrainModels.adapterError) {
    box.textContent = 'Run 一覧を更新してください。';
    return;
  }
  const columns = ['Run ID', 'Rank / Alpha', '対象層', 'サイズ', '最終 Loss', '操作'];
  try {
    const rows = await api('/api/lora/adapters/summary');
    if (revision !== adapterRevision) return;
    if (!rows.length) {
      box.textContent = '保存済みの LoRA アダプタはありません。';
      return;
    }
    const body = rows.map((row) => {
      const choose = h('button', {
        type: 'button', class: 'btn', 'aria-label': `マージ元に設定 ${row.run_id}`,
        disabled: !posttrainModels.adapters.includes(row.run_id),
        onclick: () => {
          $('#adapter-run').value = row.run_id;
          $('#adapter-run').focus();
        },
      }, 'マージ元に設定');
      const cells = [row.run_id, `${row.rank ?? '?'} / ${row.alpha ?? '?'}`,
        row.targets?.join(', ') ?? '不明', row.adapter_bytes == null ? '不明' : fmtBytes(row.adapter_bytes),
        fmtLoss(row.final_loss), choose];
      return h('tr', null, cells.map((cell, i) => h('td', { 'data-label': columns[i] }, cell)));
    });
    box.replaceChildren(h('table', { 'aria-labelledby': 'adapter-title' },
      h('thead', null, h('tr', null, columns.map((label) => h('th', { scope: 'col' }, label)))),
      h('tbody', null, body)));
  } catch {
    if (revision === adapterRevision) box.replaceChildren('比較を取得できません。 ',
      h('button', { class: 'btn', type: 'button', onclick: refreshAdapterSummary }, '再試行'));
  }
}

function exportMerged(merged) {
  const source = $('#export-ckpt');
  const key = ckptKey(merged);
  if (source.matches(':disabled') || !Array.from(source.options).some((option) => option.value === key)) {
    announce('書き出し元を選択できません。一覧を更新して再試行してください。');
    return;
  }
  source.value = key;
  exportEdited = false;
  $('#export-format').value = 'gguf';
  exportOptions();
  $('#export-precision').value = 'q4_0';
  $('#export-precision').dispatchEvent(new Event('change'));
  openGuideTool('export');
  $('#export-precision').focus({ preventScroll: true });
}

async function submitMerge(event) {
  event.preventDefault();
  const button = $('#merge-form button');
  const status = $('#merge-status');
  const output = $('#merge-id');
  const body = { adapter_run: $('#adapter-run').value, run_id: output.value };
  button.disabled = true;
  button.setAttribute('aria-busy', 'true');
  status.textContent = 'マージ中';
  output.removeAttribute('aria-invalid');
  try {
    const merged = await api('/api/lora/merge', { body });
    status.textContent = `${merged.run_id} / ${merged.which} を保存しました。Playground で選択できます。`;
    await refreshCheckpoints();
    status.append(h('button', { type: 'button', class: 'btn', onclick: () => exportMerged(merged) },
      'このマージ済みをエクスポート'));
  } catch (error) {
    status.replaceChildren(errorNotice(error));
    if (error.status === 422 && /output run exists|run_id/.test(error.message)) {
      output.setAttribute('aria-invalid', 'true');
      output.focus();
    } else if (error.status === 422 || error.status === 404) $('#adapter-run').focus();
  } finally {
    button.removeAttribute('aria-busy');
    button.disabled = !$('#adapter-run').value;
  }
}

function bindTraining() {
  bindRunReport();
  createCharts();
  compareChart = createChart($('#run-compare-plot'), {
    ...compareMetrics.loss, series: [], emptyText: 'この指標の計測値はありません', showMissing: true,
    onOverlap: showCompareOverlap,
  });
  for (const button of $$('[data-compare-metric]')) {
    button.addEventListener('click', () => {
      compareMetric = button.dataset.compareMetric;
      renderRunComparison();
    });
  }
  $('#config-diff').addEventListener('click', () => {
    diffOnly = !diffOnly;
    renderConfigComparison();
  });
  $('#run-compare-clear').addEventListener('click', () => {
    compareIds.clear();
    refreshRunComparison();
    ($('#runs-table input:not(:disabled)') ?? $('#runs-refresh')).focus();
  });
  syncJobKind();
  $('#merge-form').addEventListener('submit', submitMerge);
  $('#merge-id').addEventListener('input', (event) => event.target.removeAttribute('aria-invalid'));
  $('#run-select').addEventListener('change', (event) => selectRun(event.target.value));
  $('#runs-refresh').addEventListener('click', async () => {
    const before = state.runId;
    await refreshRuns();
    if (compareFailed.size) refreshRunComparison();
    refreshGuide();
    if (before && before === state.runId) selectRun(before);
  });
  $('#table-details').addEventListener('toggle', () => { if ($('#table-details').open) renderTable(); });
  const form = $('#job-form');
  const readinessFields = new Set(['preset', 'source', 'source_which', 'reference', 'reference_which', 'model', 'dataset']);
  form.addEventListener('reset', clearClone);
  form.addEventListener('submit', submitJob);
  form.addEventListener('input', (event) => {
    const input = event.target;
    if (input.name === 'kind') clearClone();
    if (input.name === 'kind' || input.name === 'lora') return syncJobKind();
    input.dataset.dirty = '1';
    if (input.hasAttribute('aria-invalid')) {
      input.removeAttribute('aria-invalid');
      $(`#e-${input.name}`).textContent = '';
    }
    if (readinessFields.has(input.name)) renderJobMethod();
  });
  renderPresetCards();
}

/* ================= チェックポイント ================= */

let exportsList = [];
let exportStatus = '';
let exportsKey = null;
const chatModels = () => [...state.checkpoints, ...exportsList];
const ckptKey = (c) => c.kind === 'export' ? `export:${c.manifest.export_name}` : `${c.run_id}/${c.which}`;
const selectedCheckpoint = () => chatModels().find((c) => ckptKey(c) === $('#ckpt-select').value);
let checkpointsKey = null;
let modelRevision = 0;
const posttrainModels = { adapters: [], hfAdapters: [], customError: false, adapterError: false, hfError: false, hf: null, pending: true };

function renderAdapters(runs, failed) {
  const select = $('#adapter-run');
  const button = $('#merge-form button');
  if (!failed) {
    const previous = select.value;
    select.replaceChildren(...(runs.length ? runs.map((id) => h('option', { value: id }, id))
      : [h('option', { value: '' }, '保存済みの LoRA なし')]));
    if (runs.includes(previous)) select.value = previous;
    select.disabled = !runs.length;
  } else {
    select.replaceChildren(h('option', { value: '' }, '取得失敗。Run 一覧を更新してください'));
    select.disabled = true;
  }
  button.disabled = select.disabled || button.hasAttribute('aria-busy');
}

async function refreshCheckpoints() {
  const revision = ++modelRevision;
  posttrainModels.pending = true;
  syncGuideCourseControls();
  syncModelStatus();
  renderGuideMatrix();
  renderJobMethod();
  const [custom, hf, lora] = await Promise.allSettled([
    api('/api/checkpoints'), api('/api/hf/adapters'), api('/api/lora/adapters'),
  ]);
  if (revision !== modelRevision) return;
  Object.assign(posttrainModels, {
    pending: false, customError: custom.status === 'rejected', adapterError: lora.status === 'rejected',
    hfError: hf.status === 'rejected',
    adapters: lora.value ?? posttrainModels.adapters, hf: hf.value?.available ?? null,
    hfAdapters: hf.value?.adapters ?? posttrainModels.hfAdapters,
  });
  renderAdapters(posttrainModels.adapters, posttrainModels.adapterError);
  refreshAdapterSummary();
  const list = custom.value ?? state.checkpoints.filter((c) => c.which !== 'HF');
  exportSources(list, custom.reason);
  for (const hint of $$('.hf-hint')) {
    hint.hidden = Boolean(hf.value?.available);
    hint.textContent = hf.status === 'rejected' ? 'HF の利用状況を取得できません。Run 一覧を更新してください。'
      : 'HF を使うには uv run --extra hf llm studio で再起動してください。';
  }
  const adapters = hf.value?.available ? hf.value.adapters.map((run_id) => ({ run_id, which: 'HF' }))
    : hf.status === 'rejected' ? state.checkpoints.filter((c) => c.which === 'HF') : [];
  const key = JSON.stringify([list, adapters]);
  const attentionSelect = $('#attn-ckpt');
  const previousAttentionKey = attentionSelect.value;
  const previousAttentionStep = state.checkpoints.find((c) => ckptKey(c) === previousAttentionKey)?.step;
  state.checkpoints = [...list, ...adapters];
  syncEvalSuiteCheckpoints(custom);
  updateGuideSources(list);
  syncGuideControls();
  renderJobMethod();
  renderChatModels();
  syncExportActions();
  if (key !== checkpointsKey && exportsList.length) benchmarkOptions(exportsList.map((c) => c.manifest));
  if (key === checkpointsKey) return;
  checkpointsKey = key;
  const sources = [...new Set(list.map((c) => c.run_id))];
  $('#source-list').replaceChildren(...sources.map((id) => h('option', { value: id })));
  for (const select of [$('#insp-ckpt'), attentionSelect]) {
    const items = list;
    const previous = select.value;
    const options = items.map((c) => h('option', { value: ckptKey(c) }, checkpointLabel(c)));
    if (!items.length || select.id === 'insp-ckpt') options.unshift(h('option', { value: '' }, items.length ? '選択なし' : 'チェックポイントなし'));
    select.replaceChildren(...options);
    select.disabled = !items.length;
    if (items.some((c) => ckptKey(c) === previous)) select.value = previous;
  }
  $('#attn-empty').hidden = Boolean(list.length);
  $('#attn-form').hidden = !list.length;
  const attentionStep = list.find((c) => ckptKey(c) === attentionSelect.value)?.step;
  if (!list.length || attentionSelect.value !== previousAttentionKey || attentionStep !== previousAttentionStep) {
    resetAttention();
  }
  renderInspector();
}

/* ================= Chat & Playground ================= */

function refreshModels() {
  return Promise.all([refreshCheckpoints(), refreshExports()]);
}

function exportReason(m) {
  if (m.format === 'gguf') return 'Studio で推論不可（llama.cpp が必要です）';
  if (m.format !== 'hf' || posttrainModels.hf) return '';
  if (posttrainModels.hf === false) return 'uv run --extra hf llm studio で再起動してください。';
  return posttrainModels.pending ? 'HF を確認中' : 'HF の利用状況を取得できません。一覧を更新してください。';
}

const checkpointLabel = (c) => `${c.run_id} / ${c.which} (step ${fmtInt(c.step)})`;
const exportLabel = (m) => `${m.export_name} · ${m.format === 'hf' ? 'HF Llama' : exportFormats[m.format]} ${exportLabels[m.precision]}`;
const sourceLabel = (m) => `元 FP32（${m.run_id} / ${m.which} / step ${fmtInt(m.step)}）`;
const legacyHint = '旧書き出し。元重みは step・構成で照合。同じ重みか確認するには書き出し直してください。';

function syncModelStatus() {
  syncEvaluation();
  const busy = posttrainModels.pending || exportStatus === 'loading';
  $('#ckpt-select').setAttribute('aria-busy', String(busy));
  const messages = [];
  if (busy) messages.push('モデル一覧を読み込み中…');
  if (posttrainModels.customError) messages.push('チェックポイントの取得に失敗しました。');
  if (exportStatus === 'error') messages.push('書き出し一覧の取得に失敗しました。');
  if (!posttrainModels.pending && !posttrainModels.customError && !state.checkpoints.some((c) => c.which !== 'HF')) messages.push('チェックポイントはありません。');
  if (exportStatus === 'empty') messages.push('書き出し済みモデルはありません。');
  if ($('#ckpt-select').dataset.missing || (!$('#compare-field').hidden && $('#compare-ckpt').dataset.missing)) {
    messages.push('選択したモデルがありません。選び直してください。');
  }
  $('#model-status').textContent = messages.join(' ');
}

function renderChatModels() {
  syncModelStatus();
  state.modelsChanged = Boolean(state.gen);
  if (state.gen) return;
  const checkpoints = state.checkpoints.filter((c) => c.which !== 'HF');
  const adapters = state.checkpoints.filter((c) => c.which === 'HF');
  for (const select of [$('#ckpt-select'), $('#compare-ckpt')]) {
    const primary = select.id === 'ckpt-select';
    const groups = [];
    const group = (label, items, describe) => {
      if (!items.length) return;
      groups.push(h('optgroup', { label }, items.map((c) => {
        const reason = c.manifest && exportReason(c.manifest);
        return h('option', { value: ckptKey(c), disabled: Boolean(reason) },
          describe(c) + (reason ? ' · ' + reason : ''));
      })));
    };
    group('チェックポイント', checkpoints, checkpointLabel);
    group('HF LoRA アダプター', adapters, (c) => `${c.run_id} / HF LoRA`);
    if (primary) group('書き出し済みモデル', exportsList, (c) => exportLabel(c.manifest));
    const key = select.dataset.chosen;
    const previous = select.value;
    select.replaceChildren(...groups);
    const options = [...select.options];
    select.disabled = !options.length;
    delete select.dataset.missing;
    if (key && !options.some((o) => o.value === key)) {
      select.dataset.missing = 'true';
      select.prepend(h('option', { value: '', disabled: true }, 'モデルを選び直してください'));
      select.value = '';
    } else if (key || options.some((o) => o.value === previous)) {
      select.value = key || previous;
    } else if (primary && posttrainModels.pending && !checkpoints.length) {
      select.prepend(h('option', { value: '', disabled: true }, 'チェックポイントを読み込み中…'));
      select.value = '';
    } else {
      const preferred = primary ? checkpoints.find((c) => c.which === 'latest')
        : state.checkpoints.find((c) => ckptKey(c) !== $('#ckpt-select').value);
      select.value = (preferred && ckptKey(preferred)) || options.find((o) => !o.disabled)?.value || '';
    }
  }
  syncContextLimit();
}

const SLIDERS = [
  { key: 'max_tokens', label: 'Max tokens', min: 1, max: 1024, step: 1, value: 128 },
  { key: 'temperature', label: 'Temperature', min: 0.05, max: 2, step: 0.05, value: 0.8 },
  { key: 'top_k', label: 'Top-k (0 で無効)', min: 0, max: 200, step: 1, value: 40 },
  { key: 'top_p', label: 'Top-p', min: 0.05, max: 1, step: 0.01, value: 0.95 },
  { key: 'repetition_penalty', label: 'Repetition penalty', min: 0.5, max: 2, step: 0.05, value: 1 },
];

const chatMode = () => selectedCheckpoint()?.which === 'HF' ? 'chat' : $('input[name="mode"]:checked').value;

// 小数刻みのスライダーは 2 桁で表示する(送信値は input.value のまま)。
const sliderText = (spec, value) => (spec.step < 1 ? Number(value).toFixed(2) : String(value));

const GENERATION_PRESETS = {
  正確: { temperature: 0.2, top_k: 20, top_p: 0.85, repetition_penalty: 1.05 },
  バランス: { temperature: 0.8, top_k: 40, top_p: 0.95, repetition_penalty: 1 },
  創造的: { temperature: 1.2, top_k: 100, top_p: 0.98, repetition_penalty: 1.1 },
};

function syncPresets() {
  for (const button of $$('#generation-presets button')) {
    const values = GENERATION_PRESETS[button.dataset.preset];
    const matches = Object.entries(values).every(([key, value]) => Number($('#s-' + key).value) === value);
    button.setAttribute('aria-pressed', String(matches));
  }
}

function syncChatHistory() {
  const toggle = $('#chat-history');
  const model = selectedCheckpoint();
  const reason = $('#compare-mode').checked ? '比較モードでは履歴を使えません。'
    : chatMode() !== 'chat' ? '続き書きでは履歴を使えません。'
    : !model ? 'モデルを選択してください。' : '';
  const key = !reason && toggle.checked ? ckptKey(model) : null;
  if (state.historyKey !== key) state.chatHistory = [];
  state.historyKey = key;
  toggle.disabled = Boolean(reason || state.gen);
  $('#history-count').textContent = `履歴 ${state.chatHistory.length / 2} 往復`;
  $('#history-note').textContent = reason || '最大31往復。長い会話は古い順に省きます。';
}

function renderSliders() {
  $('#generation-presets').replaceChildren(...Object.entries(GENERATION_PRESETS).map(([label, values]) =>
    h('button', { type: 'button', class: 'btn', 'data-preset': label, onclick: () => {
      for (const [key, value] of Object.entries(values)) {
        const input = $('#s-' + key);
        input.value = value;
        input.dispatchEvent(new Event('input'));
      }
    } }, label)));
  $('#sliders').replaceChildren(...SLIDERS.map((spec) => {
    const id = `s-${spec.key}`;
    const output = h('output', { for: id }, sliderText(spec, spec.value));
    const input = h('input', { id, type: 'range', min: spec.min, max: spec.max, step: spec.step, value: spec.value });
    input.addEventListener('input', () => {
      output.textContent = sliderText(spec, input.value);
      syncPresets();
    });
    return h('div', { class: 'slider' }, h('label', { for: id }, spec.label), output, input);
  }));
  syncPresets();
}

function missingSource(m) {
  return !posttrainModels.pending && !posttrainModels.customError &&
    !state.checkpoints.some((c) => c.run_id === m.run_id && c.which === m.which);
}

function comparisonModel() {
  if (!$('#compare-mode').checked) return null;
  const selected = selectedCheckpoint();
  if (selected?.manifest) return missingSource(selected.manifest) ? null : selected;
  return state.checkpoints.find((c) => ckptKey(c) === $('#compare-ckpt').value);
}

function syncContextLimit() {
  const input = $('#s-max_tokens');
  const selected = selectedCheckpoint();
  const m = selected?.manifest;
  const unavailable = Boolean(m && missingSource(m));
  const toggle = $('#compare-mode');
  toggle.disabled = Boolean(state.gen) || unavailable;
  if (unavailable) toggle.checked = false;
  const compare = toggle.checked;
  $('#compare-field').hidden = !compare || Boolean(m);
  const info = $('#export-info');
  info.hidden = !m;
  info.replaceChildren();
  if (m) {
    if (compare) {
      info.append(h('strong', null, 'Before · ' + sourceLabel(m)));
      if (!m.source_sha256) info.append(h('p', null, legacyHint));
    }
    info.append(h('strong', null, (compare ? 'After · ' : '') + exportLabel(m)));
    const notes = [
      unavailable && '元のチェックポイントがないため比較できません。',
      compare && '同じ設定で順に生成。結果は抽選で変わります。',
      m.precision === 'int8' && '読み込み時に INT8 を FP32 に展開。',
      (compare || m.precision === 'int8') && 'CUDA では自動キャスト。',
    ].filter(Boolean);
    if (notes.length) info.append(h('p', { id: 'compare-note' }, notes.join('')));
    if (exportReason(m)) info.append(h('p', null, exportReason(m)));
  }
  syncModelStatus();
  syncChatHistory();
  $('#chat-mode').hidden = selected?.which === 'HF';
  $('.topk').hidden = $('#chat-mode').hidden || $('#compare-mode').checked;
  $('#prompt').placeholder = chatMode() === 'chat' ? '日本の首都は？' : 'Once upon a time';
  renderLogEmpty();
  input.min = m ? 0 : 1;
  const reserve = m ? (chatMode() === 'chat' ? 3 : 1) : 0;
  input.max = Math.max(0, Math.min(1024, (selected?.config?.context_len ?? 1024) - reserve, comparisonModel()?.config?.context_len ?? Infinity));
  $('output[for="s-max_tokens"]').textContent = input.value;
}

/** 生成はチェックポイントがある時だけ、履歴の消去は消す対象がある時だけ押せる。 */
function syncChatActions() {
  const selected = selectedCheckpoint();
  $('#gen-send').disabled = Boolean(state.gen) || !selected || Boolean(selected.manifest && exportReason(selected.manifest))
    || ($('#compare-mode').checked && !comparisonModel());
  $('#chat-clear').disabled = !state.gen && !$('#log .turn');
}

function renderLogEmpty() {
  syncChatActions();
  const log = $('#log');
  if ($('.turn', log)) return;
  if (!chatModels().length) {
    if ($('#model-status').textContent && (posttrainModels.pending || posttrainModels.customError || ['loading', 'error'].includes(exportStatus))) {
      log.replaceChildren(emptyState($('#model-status').textContent));
      return;
    }
    log.replaceChildren(emptyState('チェックポイントがありません', '事前学習が最初の評価間隔に達すると、ここで生成を試せます。', {
      commands: [CMD.data, CMD.tokenizer, CMD.pretrain],
      actions: h('button', { type: 'button', class: 'btn btn-small', onclick: refreshModels }, icon('refresh'), '一覧を更新'),
    }));
    return;
  }
  const chat = chatMode() === 'chat';
  const history = $('#chat-history');
  const examples = chat ? ['日本の首都は？', 'Two plus two?'] : ['Once upon a time', '日本の首都は'];
  log.replaceChildren(emptyState(
    chat ? '質問を入力してください' : '続きを書かせる文章を入力してください',
    chat ? (history.checked && !history.disabled
      ? 'SFT 済みのチェックポイント向けです。前の会話を引き継いで質問できます。'
      : 'SFT 済みのチェックポイント向けです。各質問は独立して処理され、前の会話は引き継がれません。') : null,
    { actions: h('div', { class: 'chips' }, examples.map((text) => h('button', {
      type: 'button',
      class: 'btn btn-small',
      onclick: () => {
        $('#prompt').value = text;
        $('#prompt').focus();
      },
    }, text))) },
  ));
}

const byteTable = (() => {
  // GPT-2 ByteLevel の文字 → バイト対応表
  const printable = [[33, 126], [161, 172], [174, 255]].flatMap(([a, b]) => Array.from({ length: b - a + 1 }, (_, i) => a + i));
  const map = new Map(printable.map((b) => [String.fromCharCode(b), b]));
  let extra = 0;
  for (let b = 0; b < 256; b++) {
    if (!printable.includes(b)) map.set(String.fromCharCode(256 + extra++), b);
  }
  return map;
})();

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { ignoreBOM: true });

function tokenBytes(token) {
  const bytes = [];
  for (const char of token) {
    const byte = byteTable.get(char);
    if (byte === undefined) bytes.push(...encoder.encode(char));
    else bytes.push(byte);
  }
  return bytes;
}

const visibleText = (text) => text.replaceAll(' ', '·').replaceAll('\n', '↵').replaceAll('\t', '⇥').replaceAll('\r', '␍');

/** トークン 1 個の表示名。文字の途中で切れている場合はバイト列を 16 進で示す。 */
function tokenLabel(token) {
  if (token === null || token === undefined) return '(不明)';
  const bytes = tokenBytes(token);
  const text = decoder.decode(new Uint8Array(bytes));
  if (text.includes('\ufffd')) return `<${bytes.map((b) => b.toString(16).padStart(2, '0').toUpperCase()).join(' ')}>`;
  return visibleText(text) || '(空)';
}

function renderTopK(data) {
  const body = $('#topk-body');
  if (!data) {
    $('#topk-meta').textContent = '';
    body.replaceChildren(emptyState('候補はまだありません', '生成を始めると、直近ステップの候補と確率が表示されます。'));
    return;
  }
  $('#topk-meta').textContent = `ステップ ${data.step}`;
  const rows = data.top.map((item) => {
    const probability = item.probability ?? item.prob ?? 0;
    const chosen = item.id === data.id;
    const bar = h('i');
    bar.style.transform = `scaleX(${probability})`;
    return h('li', { class: 'prob', 'data-chosen': String(chosen), 'data-zero': String(probability === 0) },
      h('span', { class: 'prob-token', title: `ID ${item.id}` }, tokenLabel(item.token)),
      h('span', { class: 'prob-value' }, probability === 0 ? '除外' : `${(probability * 100).toFixed(1)}%`),
      h('span', { class: 'prob-bar', 'aria-hidden': 'true' }, bar),
      h('span', { class: 'prob-note' }, `ID ${item.id}${chosen ? ' / 選択されたトークン' : ''}`),
    );
  });
  const foot = data.top.some((item) => item.id === data.id) ? null
    : h('p', { class: 'topk-foot' }, `選択されたトークン (ID ${data.id})は Top-10 の外から抽選されました。`);
  body.replaceChildren(h('ol', { class: 'prob-list' }, rows), ...(foot ? [foot] : []));
}

async function readEvents(response, onEvent) {
  const reader = response.body.getReader();
  const utf8 = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += utf8.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf('\n\n')) >= 0) {
      const lines = buffer.slice(0, end).split('\n');
      buffer = buffer.slice(end + 2);
      const name = lines.find((l) => l.startsWith('event:'))?.slice(6).trim() ?? 'message';
      const data = lines.filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trimStart()).join('\n');
      if (data) onEvent(name, JSON.parse(data));
    }
  }
}

function setGenerating(active) {
  if (currentTab() === 'guide') syncGuideControls();
  $('#gen-stop').hidden = !active;
  syncChatActions();
  $('#compare-mode').disabled = active || Boolean(selectedCheckpoint()?.manifest && missingSource(selectedCheckpoint().manifest));
  $('#compare-ckpt').disabled = active || !state.checkpoints.length;
  $('#ckpt-select').disabled = active || !chatModels().length;
  $('#chat-mode').disabled = active;
  syncChatHistory();
  for (const input of $$('#sliders input, #generation-presets button')) input.disabled = active;
  syncExportActions();
  if (!active && state.modelsChanged) renderChatModels();
  $('#log').setAttribute('aria-busy', String(active));
}

async function streamCard(item, settings, chat, compare, signal) {
  signal.throwIfAborted();
  const log = $('#log');
  const status = $('#gen-meta');
  const { card, model, label, output, meta } = item;
  const hf = model.which === 'HF';
  const body = { ...settings };
  let endpoint = '/api/generate/stream';
  if (model.manifest) {
    endpoint = '/api/export/generate/stream';
    Object.assign(body, { export_name: model.manifest.export_name, side: item.side, chat });
  } else {
    body.run_id = model.run_id;
    if (hf) endpoint = '/api/hf/generate/stream';
    else Object.assign(body, { which: model.which, chat });
  }
  card.dataset.busy = '';
  status.textContent = 'モデルを読み込み中';
  const update = (text) => { meta.textContent = compare ? text : `${label} ・ ${text}`; };
  update(status.textContent);
  const begin = performance.now();
  let started = 0;
  let outcome = '';
  let finished = false;
  let latest = null;
  let frame = 0;
  const stats = () => {
    const elapsed = Math.max(0.001, (performance.now() - begin) / 1000);
    return `${item.count} tokens / ${elapsed.toFixed(3)} s / ${fmtRate(item.count / elapsed)} tok/s`;
  };
  try {
    const response = await request(endpoint, { body, signal });
    signal.throwIfAborted();
    status.textContent = '生成中';
    update('生成中');
    announce('生成を開始しました');
    await readEvents(response, (name, data) => {
      signal.throwIfAborted();
      if (name === 'done') finished = true;
      if (name !== 'token') return;
      started ||= performance.now();
      if (data.id !== null) item.count++;
      const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
      output.appendData(data.text);
      if (follow) log.scrollTop = log.scrollHeight;
      if (!compare && data.top.length) latest = { step: item.count, id: data.id, top: data.top };
      frame ||= requestAnimationFrame(() => {
        frame = 0;
        if (signal.aborted) return;
        const seconds = (performance.now() - started) / 1000;
        const count = item.count;
        status.textContent = `${count} tokens${count > 1 && seconds > 0 ? ` / ${fmtRate((count - 1) / seconds)} tok/s` : ''}`;
        update('生成中 · ' + stats());
        if (latest) renderTopK(latest);
      });
    });
    signal.throwIfAborted();
    if (!finished) throw new ApiError(-1, '生成の接続が途中で切れました');
    outcome = item.count ? `完了 · ${stats()}` : settings.max_tokens === 0
      ? '出力なし（最大トークン数 0）' : '出力なし（最初のトークンで終了）';
  } catch (error) {
    outcome = signal.aborted ? `中断しました (${item.count} tokens)` : '失敗';
    if (!signal.aborted && error.status === 409) outcome += ' · GPU は使用中です';
    if (!signal.aborted && (!error.status || error.status === -1)) {
      outcome += ' · 接続が切れました';
      throw new ApiError(-1, '接続が切れました。もう一度生成してください。');
    }
    throw error;
  } finally {
    cancelAnimationFrame(frame);
    if (latest && !signal.aborted) renderTopK(latest);
    delete card.dataset.busy;
    update(outcome);
  }
  return outcome;
}

async function generate(event) {
  event.preventDefault();
  if (state.gen) return;
  const errorBox = $('#chat-error');
  errorBox.replaceChildren();
  const ckpt = selectedCheckpoint();
  if (!ckpt || $('#gen-send').disabled) return;
  const area = $('#prompt');
  const prompt = area.value.toWellFormed?.() ?? area.value;
  const chat = chatMode() === 'chat';
  if (chat && !prompt.trim()) {
    errorBox.replaceChildren(notice({ title: '質問が空です', text: '質問を入力してください。空のまま生成できるのは続き書きモードだけです。' }));
    area.focus();
    return;
  }
  const second = comparisonModel();
  const settings = { prompt };
  const history = state.historyKey ? state.chatHistory : null;
  const question = { role: 'user', content: prompt };
  if (history) settings.messages = [...history, question];
  for (const spec of SLIDERS) settings[spec.key] = Number($(`#s-${spec.key}`).value);

  const controller = new AbortController();
  const generation = ++state.generationSeq;
  state.gen = controller;
  if (chat) area.value = '';
  const draft = area.value;
  const revision = state.draftRevision;
  setGenerating(true);
  renderTopK(null);

  const turn = h('article', { class: chat && !second ? 'turn turn-chat' : 'turn' },
    chat || second ? h('p', { class: 'turn-user' }, prompt) : null);
  const grid = second ? h('div', { class: 'comparison' }) : turn;
  if (second) turn.append(grid);
  const cards = (second ? [ckpt, second] : [ckpt]).map((model, index) => {
    const side = second && !index ? 'fp32' : 'exported';
    const m = model.manifest;
    const label = m ? (side === 'fp32' ? sourceLabel(m) : exportLabel(m)) : `${model.run_id} / ${model.which}`;
    const output = document.createTextNode('');
    const meta = h('p', { class: 'turn-meta' }, second ? '待機中' : label);
    const card = second ? h('section', null, h('h3', null, index ? 'After · ' : 'Before · ', label)) : turn;
    if (m && side === 'fp32' && !m.source_sha256) card.append(h('p', { class: 'hint' }, legacyHint));
    card.append(meta, h('p', { class: 'turn-text' }, chat || second ? null : prompt,
      h('span', { class: chat || second ? null : 'gen' }, output)));
    if (second) grid.append(card);
    return { card, model, side, label, output, meta, count: 0 };
  });
  const log = $('#log');
  $('.empty', log)?.remove();
  log.append(turn);
  log.scrollTop = log.scrollHeight;
  const status = $('#gen-meta');
  let outcome = '';
  let active;
  try {
    // Drain the full SSE response before B requests the single GPU slot.
    for (const item of cards) {
      active = item;
      outcome = await streamCard(item, settings, chat, Boolean(second), controller.signal);
    }
    if (generation !== state.generationSeq) return;
    if (history === state.chatHistory && !controller.signal.aborted && active.output.data.trim()) {
      history.push(question, { role: 'assistant', content: active.output.data });
      // Leave room for the next user message within the API's 64-message limit.
      if (history.length > 62) history.splice(0, 2);
    }
    if (!ckpt.manifest) store.set('slm-observed', ckptKey(ckpt));
    if (second) outcome = '比較完了';
  } catch (error) {
    if (generation !== state.generationSeq) return;
    outcome = controller.signal.aborted ? `中断しました (${active.count} tokens)` : '失敗';
    if (second && active === cards[0]) cards[1].meta.textContent = '未実行';
    const edited = revision !== state.draftRevision;
    if (!edited && area.value === draft) area.value = prompt;
    if (!controller.signal.aborted) {
      const missingSource = error.status === 404 && error.message === 'Source checkpoint not found';
      const changedSource = error.status === 422 && error.message === 'Source checkpoint changed, re-export the model';
      if (ckpt.manifest && active.side === 'fp32' && (missingSource || changedSource)) {
        errorBox.replaceChildren(notice({
          title: missingSource ? '元のチェックポイントがありません' : '元のモデルを確認できません',
          text: '元ファイルを確認し、変更があれば書き出し直してください。単体でも生成できます。',
        }, { actions: h('button', { type: 'button', class: compare ? 'btn export-compare' : 'btn export-chat', onclick: () => launchExport(ckpt.manifest, false) }, 'チャットで試す') }));
      } else {
        errorBox.replaceChildren(errorNotice(error));
      }
      if (error.status === 422 && !edited && currentTab() === 'chat') area.focus();
    }
  } finally {
    if (generation === state.generationSeq) {
      status.textContent = outcome;
      announce(`生成: ${outcome}`);
      state.gen = null;
      setGenerating(false);
      renderLogEmpty();
    }
  }
}

function bindChat() {
  renderSliders();
  renderTopK(null);
  $('#chat-refresh').addEventListener('click', refreshModels);
  $('#composer').addEventListener('submit', generate);
  $('#gen-stop').addEventListener('click', () => {
    state.gen?.abort();
    $('#prompt').focus();
  });
  $('#chat-history').addEventListener('change', () => {
    syncChatHistory();
    renderLogEmpty();
  });
  $('#chat-clear').addEventListener('click', () => {
    state.chatHistory = [];
    state.generationSeq++;
    state.gen?.abort();
    state.gen = null;
    setGenerating(false);
    $('#log').replaceChildren();
    $('#chat-error').replaceChildren();
    $('#gen-meta').textContent = '';
    renderTopK(null);
    renderLogEmpty();
    $('#prompt').focus(); // ボタンが非活性になるのでフォーカスを入力欄へ移す
    announce('履歴を消去しました');
  });
  $('#prompt').addEventListener('input', () => { state.draftRevision++; });
  $('#prompt').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) {
      event.preventDefault();
      $('#composer').requestSubmit();
    }
  });
  $('#compare-mode').addEventListener('change', () => {
    const other = state.checkpoints.find((c) => c !== selectedCheckpoint());
    if (other && !selectedCheckpoint()?.manifest && comparisonModel() === selectedCheckpoint()) {
      $('#compare-ckpt').dataset.chosen = $('#compare-ckpt').value = ckptKey(other);
    }
    syncContextLimit();
  });
  for (const id of ['ckpt-select', 'compare-ckpt']) {
    $('#' + id).addEventListener('change', (event) => {
      event.target.dataset.chosen = event.target.value;
      delete event.target.dataset.missing;
      $('#chat-error').replaceChildren();
      syncContextLimit();
    });
  }
  for (const radio of $$('input[name="mode"]')) {
    radio.addEventListener('change', () => {
      $('#chat-error').replaceChildren();
      syncContextLimit();
    });
  }
}

/* ================= Tokenizer Lab ================= */

const TOKEN_SAMPLES = [
  ['日本語', '東京の歴史を、短く教えてください。'],
  ['English', 'Once upon a time, there was a tiny robot who loved reading.'],
  ['日英混在', 'LLM は「Transformer」で次のトークンを予測します。'],
  ['コード', 'def add(a, b):\n    return a + b  # 2 + 3 = 5'],
];
const TOKEN_LIMIT = 2000;
let tokenTimer = 0;
let tokenizerNeedsInspect = false;
let tokenRequest = null;

function renderTokenStats(data) {
  const stat = (label, value) => h('div', null, h('dt', null, label), h('dd', null, value));
  $('#tok-stats').replaceChildren(
    stat('トークン数', data ? fmtInt(data.ids.length) : '未取得'),
    stat('文字数', data ? fmtInt(data.characters) : '未取得'),
    stat('UTF-8 バイト数', data ? fmtInt(data.bytes.length) : '未取得'),
    stat('圧縮率 (文字 / トークン)', data ? data.compression.toFixed(2) : '未取得'),
  );
}

/** トークン列を、UTF-8 の文字境界で区切れる最小のまとまりに分ける。 */
function clusterTokens(tokens, inputBytes) {
  const input = new Uint8Array(inputBytes);
  const clusters = [];
  let offset = 0;
  let start = 0;
  let members = [];
  for (let i = 0; i < tokens.length; i++) {
    const bytes = tokenBytes(tokens[i]);
    if (bytes.some((b, n) => input[offset + n] !== b)) return null;
    offset += bytes.length;
    members.push(i);
    if (offset === input.length || (input[offset] & 0xc0) !== 0x80) {
      clusters.push({ text: decoder.decode(input.subarray(start, offset)), members });
      start = offset;
      members = [];
    }
  }
  return offset === input.length ? clusters : null;
}

function segmentNodes(text) {
  return text.split(/([ \n\t\r])/).filter(Boolean).flatMap((part) => {
    if (part === ' ') return [h('span', { class: 'ws' }, '·')];
    if (part === '\n') return [h('span', { class: 'ws' }, '↵'), '\n'];
    if (part === '\t') return [h('span', { class: 'ws' }, '⇥'), '\t'];
    if (part === '\r') return [h('span', { class: 'ws' }, '␍')];
    return [part];
  });
}

function highlightCluster(index) {
  for (const el of $$('#panel-tokenizer .is-active')) el.classList.remove('is-active');
  if (index === undefined) return;
  for (const el of $$(`#panel-tokenizer [data-cluster="${index}"]`)) el.classList.add('is-active');
}

function renderTokens(data) {
  const clusters = clusterTokens(data.tokens, data.bytes)
    ?? data.tokens.map((token, i) => ({ text: decoder.decode(new Uint8Array(tokenBytes(token))), members: [i] }));
  const segments = [];
  const chips = [];
  let split = false;
  for (let c = 0; c < clusters.length && chips.length < TOKEN_LIMIT; c++) {
    const { text, members } = clusters[c];
    const color = String(c % 5);
    const ids = members.map((i) => data.ids[i]).join(', ');
    split ||= members.length > 1;
    segments.push(h('span', {
      class: 'seg',
      'data-color': color,
      'data-cluster': c,
      'data-split': members.length > 1,
      title: `ID ${ids}`,
    }, segmentNodes(text), members.length > 1 ? h('sup', null, String(members.length)) : null));
    for (const i of members) {
      chips.push(h('button', {
        type: 'button',
        class: 'tid',
        tabindex: chips.length ? '-1' : '0',
        'data-color': color,
        'data-cluster': c,
        'aria-label': `${chips.length + 1} 番目のトークン ${tokenLabel(data.tokens[i])}、ID ${data.ids[i]}`,
      }, h('span', null, tokenLabel(data.tokens[i])), h('small', null, String(data.ids[i]))));
    }
  }
  const omitted = data.ids.length - chips.length;
  $('#tok-view').replaceChildren(
    ...segments,
    ...(omitted > 0 ? [h('p', { class: 'tok-note' }, `表示を軽くするため、残り ${fmtInt(omitted)} トークンは省略しています。`)] : []),
    ...(split ? [h('p', { class: 'tok-note' }, '破線の下線は、複数のトークンが 1 文字を分け合っている箇所です。右肩の数字はトークン数です。')] : []),
  );
  $('#tok-ids').replaceChildren(...chips);
}

async function inspect() {
  clearTimeout(tokenTimer);
  tokenizerNeedsInspect = false;
  resetBpe();
  tokenRequest?.abort();
  const raw = $('#tok-text').value;
  const text = raw.toWellFormed?.() ?? raw;
  const message = $('#tok-message');
  const result = $('#tok-result');
  if (!text) {
    renderTokenStats({ ids: [], characters: 0, bytes: [], compression: 0 });
    result.hidden = true;
    message.replaceChildren(emptyState('テキストが空です', 'テキストを入力するか、サンプルを選ぶと分割結果が表示されます。'));
    return;
  }
  const controller = new AbortController();
  tokenRequest = controller;
  try {
    loadBpe(text, controller.signal);
    const data = await api('/api/tokenizer/inspect', { body: { text }, signal: controller.signal });
    if (controller.signal.aborted) return;
    message.replaceChildren();
    renderTokenStats(data);
    renderTokens(data);
    result.hidden = false;
  } catch (error) {
    if (error.name === 'AbortError' || controller.signal.aborted) return;
    tokenizerNeedsInspect = true;
    renderTokenStats(null);
    result.hidden = true;
    message.replaceChildren(errorNotice(error, {
      error: error.status !== 404,
      actions: h('button', { type: 'button', class: 'btn btn-small', onclick: inspect }, icon('refresh'), '再試行'),
    }));
  }
}

function initializeTokenizer() {
  const area = $('#tok-text');
  if (!area.dataset.initialized) {
    area.dataset.initialized = '1';
    if (!area.value && !area.dataset.dirty) {
      area.value = guide.course?.dataset === 'wiki-ja' ? '日本の首都は東京です。' : 'Once upon a time';
    }
    inspect();
  } else if (tokenizerNeedsInspect) {
    inspect();
  }
}

function bindTokenizer() {
  const area = $('#tok-text');
  area.addEventListener('input', () => {
    area.dataset.dirty = '1';
    tokenRequest?.abort();
    resetBpe();
    clearTimeout(tokenTimer);
    tokenTimer = setTimeout(inspect, 180);
  });
  $('#tok-samples').replaceChildren(...TOKEN_SAMPLES.map(([label, text]) => h('button', {
    type: 'button',
    class: 'btn btn-small',
    onclick: () => {
      area.dataset.dirty = '1';
      area.value = text;
      inspect();
    },
  }, label)));

  const ids = $('#tok-ids');
  const activate = (event) => {
    const el = event.target.closest('[data-cluster]');
    highlightCluster(el?.dataset.cluster);
  };
  for (const root of [ids, $('#tok-view')]) {
    root.addEventListener('pointerover', activate);
    root.addEventListener('pointerleave', () => highlightCluster());
  }
  ids.addEventListener('focusin', activate);
  ids.addEventListener('focusout', () => highlightCluster());
  ids.addEventListener('click', (event) => {
    const chip = event.target.closest('.tid');
    if (!chip) return;
    highlightCluster(chip.dataset.cluster);
    $(`#tok-view [data-cluster="${chip.dataset.cluster}"]`)?.scrollIntoView({ block: 'nearest' });
  });
  ids.addEventListener('keydown', (event) => {
    const chips = $$('.tid', ids);
    const index = chips.indexOf(document.activeElement);
    const next = { ArrowRight: index + 1, ArrowDown: index + 1, ArrowLeft: index - 1, ArrowUp: index - 1, Home: 0, End: chips.length - 1 }[event.key];
    if (index < 0 || next === undefined) return;
    event.preventDefault();
    const target = chips[Math.min(chips.length - 1, Math.max(0, next))];
    chips[index].tabIndex = -1;
    target.tabIndex = 0;
    target.focus();
  });
}

/* ================= 量子化・エクスポート ================= */

const exportPrecisions = { gguf: ['f16', 'f32', 'q8_0', 'q4_0'], hf: ['f16', 'f32', 'bf16'], checkpoint: ['int8'] };
const exportLabels = { f16: 'FP16', f32: 'FP32', q8_0: 'Q8_0', q4_0: 'Q4_0', bf16: 'BF16', int8: 'INT8' };
const exportFormats = { gguf: 'GGUF', hf: 'Hugging Face', checkpoint: 'Studio' };
let exportEdited = false;
let exportRequest = 0;

function suggestExport() {
  if (exportEdited) return;
  const [run, which] = $('#export-ckpt').value.split('/');
  const suffix = `-${which}-${$('#export-format').value}-${$('#export-precision').value}`;
  $('#f-export_name').value = run ? run.slice(0, 80 - suffix.length) + suffix : '';
}

function exportOptions() {
  const choices = exportPrecisions[$('#export-format').value];
  $('#export-precision').replaceChildren(...choices.map((value) => h('option', { value }, exportLabels[value])));
  suggestExport();
}

function exportSources(list, error) {
  const select = $('#export-ckpt');
  const status = $('#export-source');
  const previous = select.value;
  const models = list.filter((c) => ['latest', 'best'].includes(c.which));
  if (error) {
    status.replaceChildren(notice({ title: 'チェックポイントを取得できません', text: '接続を確認し、「一覧を更新」で再試行してください。' }));
  } else {
    select.replaceChildren(...models.map((c) => h('option', { value: ckptKey(c) },
      `${c.run_id} / ${c.which} / step ${fmtInt(c.step)}`)));
    if (models.length) {
      select.value = models.some((c) => ckptKey(c) === previous) ? previous : ckptKey(models.find((c) => c.which === 'latest') ?? models[0]);
      status.replaceChildren();
      if (previous !== select.value) suggestExport();
    } else {
      status.replaceChildren(emptyState('チェックポイントがありません', '事前学習を行うか、LoRA をマージしてから一覧を更新してください。'));
    }
  }
  $('#export-form').hidden = !models.length && !select.value;
  $('#export-form fieldset').disabled = Boolean(error) || !models.length || $('#export-form').getAttribute('aria-busy') === 'true';
}

function exportSummary(m) {
  const before = m.source_weight_bytes;
  const after = m.export_weight_bytes;
  const diff = m.max_abs_diff;
  return h('div', { class: 'stack' },
    h('strong', { class: 'export-size' }, `重み　FP32 ${fmtBytes(before)} → ${exportLabels[m.precision]} ${fmtBytes(after)}`),
    meter('削減量', before - after, before, fmtBytes(before - after)),
    h('div', { class: 'export-summary' },
      h('span', null, 'コサイン類似度 ', h('code', null, fmtFixed(m.cosine_similarity, 8))),
      h('span', null, '最大絶対誤差 ', h('code', null, diff ? diff.toExponential(4) : '0'))),
    h('p', { class: 'hint' }, '元の重みに近いほど、類似度は 1 に、最大絶対誤差は 0 に近づきます。'),
    h('div', { class: 'export-summary' }, h('code', null, m.path), h('span', null, '実ファイル ', h('code', null, fmtBytes(m.artifact_bytes)))));
}

function benchmarkOptions(items) {
  const select = $('#benchmark-name');
  const previous = select.value;
  const options = items.map((m) => h('option', { value: m.export_name, disabled: m.format === 'gguf' || missingSource(m) },
    `${m.export_name} · ${exportFormats[m.format]} ${exportLabels[m.precision]}`,
    m.format === 'gguf' ? '（llama.cpp が必要）' : missingSource(m) ? '（元のモデルなし）' : ''));
  select.replaceChildren(...options);
  const available = options.filter((option) => !option.disabled);
  select.value = available.find((option) => option.value === previous)?.value ?? available[0]?.value ?? '';
  if (previous !== select.value) select.dispatchEvent(new Event('input', { bubbles: true }));
  $('#benchmark-hint').textContent = available.length
    ? '同じ入力から毎回、確率が最も高いトークンを選びます。Studio INT8 は読み込み時に FP32 に展開します。'
    : 'Studio INT8 または Hugging Face 形式で書き出してください。GGUF の推論には llama.cpp が必要です。';
  $('#benchmark-form fieldset').disabled = !select.value || $('#benchmark-form').getAttribute('aria-busy') === 'true';
}

function benchmarkResult(data) {
  const { source, comparison: c } = data;
  const metric = (label, value) => h('div', { class: 'export-summary' }, h('span', null, label), h('code', null, value));
  const column = (title, row) => h('section', { class: 'stack' },
    h('h4', null, title),
    metric('読み込み', `${fmtFixed(row.load_ms, 2)} ms`),
    metric('生成時間', `${fmtFixed(row.generate_ms, 2)} ms`),
    metric('生成速度', row.tokens_per_second == null ? '未計測' : `${fmtFixed(row.tokens_per_second, 2)} tokens/s`),
    metric('生成トークン数', fmtInt(row.generated_tokens)),
    h('div', { class: 'benchmark-text' },
      h('strong', null, '生成テキスト'),
      h('p', null, row.text || '（表示できる文字なし）')),
    h('details', null, h('summary', null, 'トークン ID'), h('code', null, row.token_ids.join(', '))));
  return h('div', { class: 'stack' },
    h('code', null, `${source.run_id} / ${source.which} / step ${fmtInt(source.step)} → ${data.export_name}`),
    h('div', { class: 'export-summary' },
      h('strong', { class: 'export-size' }, `トークン一致率 ${fmtPercent(c.token_match_rate)}`),
      h('span', null, c.exact_match ? '完全一致' : `最初の差分は ${fmtInt(c.first_diff_index)}（0 始まり）`)),
    h('div', { class: 'export-summary' },
      metric('重みのサイズ比（FP32 比）', fmtPercent(c.size_ratio)),
      metric('重みのコサイン類似度', fmtFixed(c.cosine_similarity, 8))),
    h('div', { class: 'benchmark-pair' }, column('元の FP32', data.fp32),
      column(`${exportFormats[data.format]} ${exportLabels[data.precision]}`, data.exported)));
}

function bindBenchmark() {
  const form = $('#benchmark-form');
  const fields = $('fieldset', form);
  const target = $('#benchmark-name');
  const status = $('#benchmark-status');
  const result = $('#benchmark-result');
  const reset = () => {
    clearFormErrors('benchmark');
    status.textContent = '';
    result.replaceChildren();
  };
  form.addEventListener('input', reset);
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (fields.disabled || !target.value) return;
    reset();
    const prompt = $('#f-bench-prompt').value;
    const max_tokens = $('#f-bench-limit').valueAsNumber;
    const errors = {};
    if (!prompt.trim()) errors['bench-prompt'] = 'プロンプトを入力してください。';
    if (!Number.isInteger(max_tokens) || max_tokens < 1 || max_tokens > 128) errors['bench-limit'] = '1〜128 の整数を入力してください。';
    if (Object.keys(errors).length) return showFieldErrors(errors);
    const body = { export_name: target.value, prompt, max_tokens, chat: $('#benchmark-chat').checked };
    const origin = document.activeElement;
    fields.disabled = true;
    form.setAttribute('aria-busy', 'true');
    status.textContent = 'CPU で元の FP32 と書き出したモデルを比較中…';
    try {
      const data = await api('/api/export/benchmark', { body });
      if (body.export_name !== target.value) return;
      result.replaceChildren(benchmarkResult(data));
      status.textContent = '比較が完了しました。';
    } catch (error) {
      if (body.export_name !== target.value) return;
      status.textContent = '';
      $('#benchmark-error').replaceChildren(/re-export|mismatch/.test(error.message)
        ? notice({ title: '書き出し時のモデルと一致しません', text: '元のチェックポイントを確認し、新しい出力名で書き出し直してください。' })
        : errorNotice(error));
    } finally {
      form.setAttribute('aria-busy', 'false');
      fields.disabled = !target.value;
      if (form.contains(origin) && document.activeElement === document.body && currentTab() === 'inspector') {
        origin.focus({ preventScroll: true });
      }
    }
  });
}

function launchExport(m, compare) {
  if (state.gen || exportReason(m)) return;
  $('#ckpt-select').dataset.chosen = ckptKey({ kind: 'export', manifest: m });
  $('#compare-mode').checked = compare;
  $('input[name="mode"][value="chat"]').checked = true;
  $('#chat-error').replaceChildren();
  renderChatModels();
  selectTab('chat', true);
  $('#prompt').focus();
}

function syncExportActions() {
  for (const [i, row] of $$('#export-history .export-row').entries()) {
    const reason = state.gen ? '生成中は起動できません。' : exportReason(exportsList[i].manifest);
    const missing = missingSource(exportsList[i].manifest);
    $('.hint', row).textContent = reason || (missing ? '元のチェックポイントがないため比較できません。' : '');
    $('.export-chat', row).disabled = Boolean(reason);
    $('.export-compare', row).disabled = Boolean(reason) || missing;
  }
}

function ollamaTest(guide, current) {
  const button = (text, primary = false) => h('button', { type: 'button', class: primary ? 'btn btn-primary' : 'btn' }, text);
  const tag = h('input', { type: 'text', value: guide.model_tag, maxlength: 128, spellcheck: 'false', autocapitalize: 'none' });
  const review = button('登録内容を確認');
  const cancel = button('キャンセル');
  const confirm = button('このタグで登録する', true);
  const message = h('p', { role: 'status' });
  const summary = h('p');
  const confirmation = h('div', { class: 'stack ollama-confirm', hidden: true, role: 'group', 'aria-label': '登録の確認' },
    summary, h('div', { class: 'results-actions' }, cancel, confirm));
  const check = button('Ollama 疎通確認');
  const badge = h('span', { class: 'badge', role: 'status' }, '未確認');
  const placeholder = (text) => h('option', { value: '' }, text);
  const models = h('select', null, placeholder('先に疎通確認を実行してください'));
  const other = h('select', null, placeholder('比較なし'));
  const prompt = h('textarea', { rows: 3, maxlength: 4096 }, 'こんにちは');
  const run = button('テスト推論を実行', true);
  const output = h('div', { class: 'stack', role: 'status' });
  let preferred = guide.model_tag;
  let pending = null;
  let busy = false;
  let names = [];

  function sync(active = busy) {
    busy = active;
    review.disabled = check.disabled = tag.disabled = prompt.readOnly = busy;
    models.disabled = busy || !names.length;
    other.disabled = busy || names.length < 2 || !models.value;
    run.disabled = busy || !models.value || models.value === other.value || !prompt.value.trim();
    registration.setAttribute('aria-busy', String(busy));
    test.setAttribute('aria-busy', String(busy));
  }
  function dismiss(focus = true) {
    if (!pending) return false;
    pending = null;
    confirmation.hidden = true;
    if (focus) review.focus();
    return true;
  }
  tag.addEventListener('input', () => { dismiss(false); message.textContent = ''; });
  cancel.addEventListener('click', () => dismiss());
  review.addEventListener('click', () => {
    if (busy) return;
    const value = tag.value;
    if (!/^[a-z0-9][a-z0-9._-]{0,95}(?::[a-z0-9][a-z0-9._-]{0,30})?$/.test(value) || value.includes('..')) {
      dismiss(false);
      message.textContent = '小文字の英数字で始め、英数字と . _ - を使ってください。連続した点は使えません。名前は96文字、コロン後のタグは31文字までです。';
      tag.focus();
      return;
    }
    pending = value.includes(':') ? value : value + ':latest';
    message.textContent = '';
    summary.textContent = `${guide.export_name}（${guide.precision.toUpperCase()}）を ${pending} として登録します。同じタグのモデルは置き換わります。残す場合は別のタグに変更してください。`;
    confirmation.hidden = false;
    cancel.focus();
  });

  function choices() {
    const previous = other.value;
    other.replaceChildren(placeholder('比較なし'), ...names.filter((name) => name !== models.value)
      .map((name) => h('option', { value: name }, name)));
    other.value = previous !== models.value && names.includes(previous) ? previous : '';
    output.replaceChildren();
    sync();
  }
  async function refresh() {
    sync(true);
    badge.textContent = '確認中…';
    names = [];
    models.replaceChildren(placeholder('モデルなし'));
    choices();
    try {
      const status = await api('/api/ollama/status');
      if (!current()) return;
      if (!status.available) {
        badge.textContent = '未起動（ollama serve で起動してください）';
        return;
      }
      names = [...new Set(status.models.map(({ name }) => name))];
      badge.textContent = `接続済み · ${fmtInt(names.length)} モデル`;
      if (!names.length) return;
      models.replaceChildren(placeholder('モデルを選択'), ...status.models.map(({ name, size }) =>
        h('option', { value: name }, size == null ? name : `${name} · ${fmtBytes(size)}`)));
      models.value = [preferred, preferred + ':latest'].find((name) => names.includes(name)) ?? '';
      choices();
    } catch (error) {
      if (!current()) return;
      badge.textContent = '一覧を取得できませんでした';
      output.replaceChildren(errorNotice(error));
    } finally {
      if (current()) sync(false);
    }
  }
  check.addEventListener('click', () => { if (!busy) { dismiss(false); return refresh(); } });
  confirm.addEventListener('click', async () => {
    if (busy || !pending || !current()) return;
    const model_tag = pending;
    dismiss();
    sync(true);
    message.textContent = '登録中…';
    try {
      const result = await api('/api/exports/' + encodeURIComponent(guide.export_name) + '/ollama/create', {
        body: { model_tag, export_created_at: guide.export_created_at, confirmed: true },
      });
      if (!current()) return;
      preferred = result.model_tag;
      message.textContent = `${preferred} を登録しました。`;
    } catch (error) {
      if (!current()) return;
      if (error.status && error.status !== 504) {
        message.textContent = ({
          409: '書き出しが変更されました。ガイドを開き直してください。',
          503: 'Ollama CLI とサーバーの起動状態を確認してください。',
          500: '一時ファイルを作成できません。空き容量を確認してください。',
          502: 'Ollama が登録に失敗しました。GGUF の対応形式を確認してください。',
        })[error.status] ?? '登録できませんでした。タグと書き出し内容を確認してください。';
        sync(false);
        review.focus();
        return;
      }
      message.textContent = '登録結果を確認できません。モデル一覧を確認してください。';
    }
    await refresh();
    if (current()) review.focus();
  });

  models.addEventListener('change', choices);
  other.addEventListener('change', () => { output.replaceChildren(); sync(); });
  prompt.addEventListener('input', () => sync());
  run.addEventListener('click', async () => {
    if (busy || run.disabled || !current()) return;
    dismiss(false);
    const targets = [models.value, other.value].filter(Boolean);
    const settings = { prompt: prompt.value, temperature: 0, num_predict: 128 };
    sync(true);
    output.replaceChildren();
    for (const model of targets) {
      const row = h('div', { class: 'stack' }, h('strong', null, model));
      const progress = h('div', null, '推論中…');
      row.append(progress);
      output.append(row);
      try {
        const result = await api('/api/ollama/generate', { body: { model, ...settings } });
        if (!current()) return;
        const { tok_per_s, total_duration_ms, eval_count } = result;
        progress.textContent = [
          '生成速度 ' + compareMetrics.tokens_per_second.format(tok_per_s),
          '総処理時間 ' + (total_duration_ms == null ? '未計測' : fmtInt(total_duration_ms) + ' ms'),
          '出力 ' + (eval_count == null ? '未計測' : fmtInt(eval_count) + ' トークン'),
        ].join(' · ');
        row.append(h('pre', null, result.response || '（空の応答）'));
      } catch (error) {
        if (!current()) return;
        progress.replaceChildren(errorNotice(error));
      }
    }
    sync(false);
  });
  const registration = h('section', { class: 'stack ollama-test' },
    h('h4', null, 'Studio から登録'),
    h('p', { class: 'hint' }, 'Ollama を起動してください。一時領域に GGUF 1 個分の空き容量が必要です。'),
    h('label', { class: 'field' }, h('span', null, 'モデル名とタグ（省略時は :latest）'), tag),
    h('div', { class: 'results-actions' }, review), confirmation, message);
  const test = h('section', { class: 'stack ollama-test' },
    h('h4', null, 'テスト推論と速度比較'),
    h('p', { class: 'hint' }, '温度 0、最大 128 トークンで順に生成します。生成速度は生成区間のみ、総処理時間はリクエスト全体の値です。ロードやキャッシュの状態で総時間が変わります。'),
    h('div', { class: 'results-actions' }, check, badge),
    h('label', { class: 'field' }, h('span', null, 'モデル'), models),
    h('label', { class: 'field' }, h('span', null, '比較先（任意）'), other),
    h('label', { class: 'field' }, h('span', null, 'プロンプト'), prompt),
    h('div', { class: 'results-actions' }, run), output);
  sync();
  return { registration, test, dismiss };
}

async function openOllamaGuide(name, trigger) {
  const panel = $('#ollama-guide');
  const close = () => {
    panel.hidden = true;
    panel.replaceChildren();
    trigger.focus();
  };
  const closeButton = h('button', { type: 'button', class: 'btn', onclick: close }, '閉じる');
  const header = h('div', { class: 'ollama-heading' }, h('h3', null, 'Ollama ガイド'), closeButton);
  let controls;
  panel.onkeydown = (event) => {
    if (event.key === 'Escape' && !event.isComposing) {
      event.preventDefault();
      if (!controls?.dismiss()) close();
    }
  };
  panel.replaceChildren(header, h('p', { role: 'status' }, 'ガイドを読み込み中…'));
  panel.hidden = false;
  closeButton.focus();
  panel.scrollIntoView({ block: 'start' });
  try {
    const guide = await api('/api/exports/' + encodeURIComponent(name) + '/ollama');
    if (!panel.contains(header)) return;
    header.firstChild.textContent = 'Ollama · ' + guide.model_tag;
    closeButton.before(h('span', { class: 'badge' }, guide.precision.toUpperCase()));
    const code = h('code', null, guide.modelfile);
    const feedback = h('span', { role: 'status' });
    async function copy() {
      try {
        await navigator.clipboard.writeText(guide.modelfile);
        feedback.textContent = 'Modelfile をコピーしました';
      } catch {
        getSelection().selectAllChildren(code);
        feedback.textContent = '選択した内容を手動でコピーしてください。';
      }
    }
    function download() {
      const href = URL.createObjectURL(new Blob([guide.modelfile], { type: 'application/octet-stream' }));
      h('a', { href, download: 'Modelfile' }).click();
      setTimeout(() => URL.revokeObjectURL(href), 1000);
    }
    const { cd, create, run, show } = guide.commands;
    panel.lastChild.remove();
    controls = ollamaTest(guide, () => !panel.hidden && panel.contains(header));
    panel.append(controls.registration, controls.test,
      h('details', null, h('summary', null, 'ターミナルで手動登録する手順'),
        h('h4', null, '1. Modelfile を保存'),
        h('p', null, '次の内容を ', h('code', null, guide.gguf_path), ' と同じフォルダーに Modelfile という名前で保存します。'),
        h('pre', null, code),
        h('div', { class: 'export-actions' },
          h('button', { type: 'button', class: 'btn', onclick: copy }, icon('copy'), 'Modelfile をコピー'),
          h('button', { type: 'button', class: 'btn', onclick: download }, 'Modelfile をダウンロード'), feedback),
        h('h4', null, '2. モデルを登録'),
        h('p', null, 'Ollama を起動し、ターミナルで順に実行します。'),
        commandList([cd, create]),
        h('h4', null, '3. テスト起動'),
        commandList([run]),
        h('p', null, 'プロンプトに「こんにちは」と入力します。/bye で終了後、次のコマンドで設定を確認できます。'),
        commandList([show]),
        h('ul', null, guide.notes.map((note) => h('li', null, note)))));
  } catch (error) {
    if (panel.contains(header)) panel.lastChild.replaceWith(errorNotice(error));
  }
}

function exportRow({ manifest: m }) {
  const action = (label, compare) => h('button', {
    type: 'button', class: compare ? 'btn export-compare' : 'btn export-chat', onclick: () => launchExport(m, compare),
  }, label);
  return h('div', { class: 'export-row' },
    h('code', null, m.path), h('span', null, `${m.run_id} / ${m.which} / step ${fmtInt(m.step)}`),
    h('code', null, `${exportFormats[m.format]} ${exportLabels[m.precision]} · ${fmtBytes(m.artifact_bytes)}`),
    h('div', { class: 'export-actions' }, action('チャットで試す', false), action('FP32 と比較', true),
      m.format === 'gguf' && h('button', {
        type: 'button', class: 'btn', 'aria-controls': 'ollama-guide',
        onclick: (event) => openOllamaGuide(m.export_name, event.currentTarget),
      }, 'Ollama ガイド'),
      deleteButton('exports', m.export_name), h('span', { class: 'hint' })));
}

async function refreshExports() {
  const id = ++exportRequest;
  const history = $('#export-history');
  history.setAttribute('aria-busy', 'true');
  exportStatus = 'loading';
  syncModelStatus();
  if (!history.childElementCount) history.textContent = '書き出し履歴を読み込み中…';
  try {
    const items = await api('/api/exports');
    if (id !== exportRequest) return;
    if (!Array.isArray(items)) throw new Error('Invalid export list');
    exportStatus = items.length ? 'ready' : 'empty';
    const key = JSON.stringify(items);
    if (key === exportsKey && history.childElementCount) return;
    $('#ollama-guide').hidden = true;
    $('#ollama-guide').replaceChildren();
    exportsKey = key;
    exportsList = items.map((manifest) => ({ kind: 'export', manifest, config: manifest.model }));
    benchmarkOptions(items);
    if (!items.length) {
      history.replaceChildren(emptyState('書き出し履歴はありません', '書き出したモデルはここに表示されます。'));
      return;
    }
    history.replaceChildren(...exportsList.map(exportRow));
    syncExportActions();
  } catch {
    if (id !== exportRequest) return;
    exportsKey = null;
    exportStatus = 'error';
    $('#benchmark-hint').textContent = '比較対象を更新できません。「一覧を更新」で再試行してください。';
    history.replaceChildren(notice({ title: '書き出し履歴を取得できません', text: '「一覧を更新」で再試行してください。' }));
  } finally {
    if (id === exportRequest) {
      history.setAttribute('aria-busy', 'false');
      renderChatModels();
    }
  }
}

/* ================= 定量評価 ================= */

let evaluating = false;
let evalListKey = null;
const EVAL_HISTORY_KEY = 'small_llm_eval_history_v1';
const EVAL_ITEM_PREFIX = 'small_llm_eval_item_v1:';
const EVAL_CLEAR_PREFIX = 'small_llm_eval_clear_v1:';
const EVAL_CLEARED_KEY = 'small_llm_eval_cleared_at_v1';
const EVAL_HISTORY_LIMIT = 50;
const EVAL_COLUMNS = ['#', '日時', 'モデル', 'Perplexity', 'DPO 勝率', 'GRPO 正答率'];
let evalHistory = [];
let evalStorageStatus = '';
let lastKnownClearedAt = 0;

function validEvalResult(result) {
  const { model, metrics, device, val_batches } = result ?? {};
  if (!metrics || typeof model?.run_id !== 'string' || typeof model.which !== 'string'
    || !Number.isFinite(model.step) || !Number.isFinite(model.context_len) || typeof model.tokenizer !== 'string'
    || typeof device !== 'string' || !Number.isFinite(val_batches)) return false;
  if (model.export_name != null && (typeof model.export_name !== 'string'
    || typeof model.format !== 'string' || typeof model.precision !== 'string')) return false;
  if ((metrics.perplexity?.window != null && !Number.isFinite(metrics.perplexity.window))
    || (metrics.grpo?.max_tokens != null && !Number.isFinite(metrics.grpo.max_tokens))) return false;
  const fields = {
    perplexity: ['perplexity', 'val_loss', 'batches', 'tokens'],
    dpo: ['win_rate', 'wins', 'total', 'mean_margin'],
    grpo: ['accuracy', 'correct', 'total'],
  };
  return Object.entries(fields).every(([name, keys]) => {
    const metric = metrics[name];
    if ((metric?.file != null && typeof metric.file !== 'string')
      || (metric?.sha256 != null && typeof metric.sha256 !== 'string')) return false;
    if (metric?.status === 'skipped') return typeof metric.reason?.message === 'string';
    if (metric?.status !== 'ok' || !keys.every((key) => Number.isFinite(metric[key]))) return false;
    return name !== 'grpo' || (Array.isArray(metric.examples) && metric.examples.every((item) =>
      typeof item?.prompt === 'string' && ['number', 'string'].includes(typeof item.expected)
      && typeof item.generated === 'string' && typeof item.correct === 'boolean'));
  });
}

function evalStorageId() {
  return crypto.randomUUID?.() ?? crypto.getRandomValues(new Uint32Array(4)).join('-');
}

function evalStorageKeys(prefix) {
  return Array.from({ length: localStorage.length }, (_, i) => localStorage.key(i))
    .filter((key) => key?.startsWith(prefix));
}

function evalClearedAt() {
  let scannedMax = 0;
  for (const key of evalStorageKeys(EVAL_CLEAR_PREFIX)) {
    const match = /^(\d+):[^:]+$/.exec(key.slice(EVAL_CLEAR_PREFIX.length));
    if (!match) continue;
    const cleared = Number(match[1]);
    if (Number.isSafeInteger(cleared)) scannedMax = Math.max(scannedMax, cleared);
  }
  try {
    const legacy = Number(localStorage.getItem(EVAL_CLEARED_KEY));
    if (Number.isSafeInteger(legacy)) scannedMax = Math.max(scannedMax, legacy);
  } catch { /* The marker names still carry their generations. */ }
  // Concurrent storage changes can make an indexed scan miss a marker.
  lastKnownClearedAt = Math.max(lastKnownClearedAt, scannedMax);
  return lastKnownClearedAt;
}

function readEvalRecord(key) {
  try { return JSON.parse(localStorage.getItem(key)); }
  catch { return null; }
}

function validEvalEntry(item) {
  const timestamp = item?.recorded_at;
  return typeof timestamp === 'string' && Number.isFinite(Date.parse(timestamp))
    && new Date(timestamp).toISOString() === timestamp && validEvalResult(item);
}

function evalRecords() {
  const records = [];
  for (const key of evalStorageKeys(EVAL_ITEM_PREFIX)) {
    const item = readEvalRecord(key);
    if (typeof item?.id === 'string' && key === EVAL_ITEM_PREFIX + item.id && Number.isSafeInteger(item.created_at)
      && validEvalEntry(item.entry)) records.push(item);
  }
  return records.sort((a, b) => a.created_at - b.created_at || a.id.localeCompare(b.id));
}

function loadEvalHistory() {
  try {
    const legacy = readEvalRecord(EVAL_HISTORY_KEY);
    const records = evalRecords();
    const cleared = evalClearedAt();
    const history = !cleared && Array.isArray(legacy) ? legacy.filter(validEvalEntry) : [];
    for (const item of records) {
      if (item.created_at > cleared) history.push(item.entry);
    }
    return history.slice(-EVAL_HISTORY_LIMIT);
  } catch { return []; }
}

function appendEvalHistory(entry) {
  try {
    const records = evalRecords();
    const generation = evalClearedAt();
    if (records.some((item) => item.created_at > generation && item.entry.recorded_at === entry.recorded_at
      && JSON.stringify(item.entry) === JSON.stringify(entry))) {
      evalHistory = loadEvalHistory();
      evalStorageStatus = '';
      return;
    }
    const created_at = Math.max(Date.now(), generation + 1);
    // Preserve sequential writes within one millisecond. Concurrent writers
    // can choose the same sequence, but never share a storage key.
    const last = records.at(-1);
    const sequence = last?.created_at === created_at ? (Number(last.id.split(':')[0]) || 0) + 1 : 0;
    const id = String(sequence).padStart(12, '0') + ':' + evalStorageId();
    const encoded = JSON.stringify({ id, created_at, entry });
    localStorage.setItem(EVAL_ITEM_PREFIX + id, encoded);
    const items = evalRecords();
    const cleared = evalClearedAt();
    items.forEach((item, i) => {
      if (item.created_at <= cleared || i < items.length - EVAL_HISTORY_LIMIT) {
        localStorage.removeItem(EVAL_ITEM_PREFIX + item.id);
      }
    });
    evalHistory = loadEvalHistory();
    evalStorageStatus = '';
  } catch {
    evalHistory = [...loadEvalHistory(), entry].slice(-EVAL_HISTORY_LIMIT);
    evalStorageStatus = '履歴をブラウザに保存できませんでした。';
  }
}

function clearEvalHistory() {
  evalHistory = [];
  evalStorageStatus = '';
  try {
    // Only delete keys already present before publishing the new generation.
    const keys = evalStorageKeys(EVAL_ITEM_PREFIX);
    const current = evalClearedAt();
    const cleared = Math.max(Date.now(), current + 1);
    // Keep all markers so readers holding an older key list retain their generation.
    localStorage.setItem(EVAL_CLEAR_PREFIX + cleared + ':' + evalStorageId(), String(cleared));
    lastKnownClearedAt = Math.max(lastKnownClearedAt, cleared);
    for (const key of keys) localStorage.removeItem(key);
    localStorage.removeItem(EVAL_HISTORY_KEY);
  } catch {
    evalStorageStatus = 'ブラウザに保存された履歴を削除できませんでした。';
  }
}

const evalModelName = (model) => model.export_name ? exportLabel(model) : checkpointLabel(model);
const evalPerplexity = (metric) => `${fmtLoss(metric.perplexity)}${metric.capped ? '（上限）' : ''}`;
const evalSkipped = (metric) => `スキップ（${metric.reason.message}）`;

function evalExportRows(history) {
  const score = (metric, format) => metric.status === 'skipped' ? evalSkipped(metric) : format(metric);
  return [EVAL_COLUMNS, ...history.map(({ model, recorded_at, metrics: { perplexity, dpo, grpo } }, i) => [
    i + 1, recorded_at, evalModelName(model), score(perplexity, evalPerplexity),
    score(dpo, (metric) => fmtPercent(metric.win_rate)), score(grpo, (metric) => fmtPercent(metric.accuracy)),
  ])];
}

function formatEvalMarkdown(history) {
  return markdownTable(evalExportRows(history));
}

function markdownTable([head, ...rows]) {
  const escape = (value) => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replace(/[\\|`*_~\[\]]/g, '\\$&').replace(/\r\n|[\r\n]/g, '<br>');
  return [head, head.map(() => '---'), ...rows].map((row) => `| ${row.map(escape).join(' | ')} |`).join('\n');
}

function formatEvalCsv(history) {
  const escape = (value) => {
    const text = String(value);
    const safe = /^[\t\r\n]|^[\s\x00-\x1f\x7f]*[=+\-@]/.test(text) ? "'" + text : text;
    return /[",\r\n]/.test(safe) ? '"' + safe.replaceAll('"', '""') + '"' : safe;
  };
  return '\uFEFF' + evalExportRows(history).map((row) => row.map(escape).join(',')).join('\r\n') + '\r\n';
}

function downloadEvalCsv(history) {
  const now = new Date();
  const pad = (value) => String(value).padStart(2, '0');
  const date = now.getFullYear() + pad(now.getMonth() + 1) + pad(now.getDate());
  const time = pad(now.getHours()) + pad(now.getMinutes()) + pad(now.getSeconds());
  downloadText(formatEvalCsv(history), 'text/csv;charset=utf-8', `small-llm-eval-${date}-${time}.csv`);
}

function downloadText(text, type, download) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = h('a', { href: url, download, hidden: true });
  try {
    document.body.append(link);
    link.click();
  } finally {
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

function syncEvaluation() {
  const select = $('#eval-model');
  const loading = posttrainModels.pending || exportStatus === 'loading';
  const failed = posttrainModels.customError || exportStatus === 'error';
  const busy = loading || evaluating;
  const count = evalHistory.length;
  const groups = [
    ['チェックポイント', state.checkpoints.filter((c) => ['latest', 'best'].includes(c.which)), checkpointLabel],
    ['Studio INT8', exportsList.filter((c) => c.manifest.format === 'checkpoint'), (c) => exportLabel(c.manifest)],
  ];
  const key = JSON.stringify([modelRevision, exportRequest]);
  if (!busy && !failed && evalListKey !== key) {
    evalListKey = key;
    const previous = select.dataset.chosen || select.value;
    select.replaceChildren(...groups.filter(([, items]) => items.length).map(([label, items, describe]) =>
      h('optgroup', { label }, items.map((c) => h('option', { value: ckptKey(c) }, describe(c))))));
    if (previous) {
      select.dataset.chosen = previous;
      select.value = previous;
      if (!select.value && select.options.length) {
        select.prepend(h('option', { value: '', disabled: true }, 'モデルを選び直してください'));
        select.value = '';
      }
    }
  }
  const empty = groups.every(([, items]) => !items.length);
  $('#eval-form').setAttribute('aria-busy', String(busy));
  select.disabled = busy || failed || empty;
  $('#eval-refresh').disabled = busy;
  $('#eval-batches').disabled = evaluating;
  $('#eval-submit').disabled = select.disabled || !select.value;
  $('#eval-clear').disabled = evaluating || !count;
  $('#eval-storage-status').textContent = evalStorageStatus;
  $('#eval-status').textContent = evaluating ? '評価を実行中…'
    : loading ? 'モデル一覧を読み込み中…'
    : failed ? '一覧を取得できません。「一覧を更新」で再試行してください。'
    : empty ? '評価できるモデルがありません。学習するか、Studio INT8 を書き出してください。'
    : !select.value ? '選択したモデルがありません。選び直してください。'
    : count ? `評価結果は ${count} 件です。条件をそろえて比較してください。`
    : 'モデルを選んで評価を実行すると、ここに結果が追加されます。';
}

function evaluationRow({ model, device, val_batches, metrics, recorded_at }, index) {
  const { perplexity: p, dpo: d, grpo: g } = metrics;
  const title = `#${index + 1} ${evalModelName(model)}`;
  const action = g.status === 'ok' ? '採点を見る' : '条件を見る';
  const cell = (label, metric, values) => {
    const attrs = { role: 'cell', 'data-label': label };
    if (metric.status === 'skipped') {
      return h('td', { ...attrs, class: 'eval-skip' }, h('span', {}, 'スキップ', h('small', {}, metric.reason.message)));
    }
    const [score, detail] = values();
    return h('td', attrs, h('span', {}, h('strong', {}, score), h('small', {}, detail)));
  };
  function showDetails() {
    const preview = $('#eval-preview');
    preview.replaceChildren(h('h3', {}, title));
    if (g.status === 'ok') {
      preview.append(h('h3', {}, `算数の採点（先頭 ${g.examples.length} 件）`),
        ...g.examples.map((item) => h('div', { class: 'eval-example' },
          h('strong', { class: item.correct ? 'hit' : 'miss' }, item.correct ? '○ 正解' : '× 不正解'),
          h('dl', {},
            h('dt', {}, '問題'), h('dd', {}, item.prompt),
            h('dt', {}, '期待値'), h('dd', {}, item.expected),
            h('dt', {}, '生成文'), h('dd', {}, h('code', {}, item.generated || '（空）'))))));
    }
    preview.append(h('details', {},
      h('summary', {}, '評価条件・SHA-256 詳細'),
      h('p', {}, model.export_name && `${checkpointLabel(model)} · `,
        `${device} · context ${model.context_len} · 検証バッチ上限 ${val_batches}`),
      h('p', {}, `Perplexity 窓幅 ${p.window} · DPO 参照補正なし、同点も集計 · GRPO greedy 最大 ${g.max_tokens} トークン`),
      h('code', {}, 'tokenizer SHA-256 ' + model.tokenizer),
      ...[p, d, g].filter((m) => m.file).map((m) => h('code', {}, m.file, m.sha256 && ' · SHA-256 ' + m.sha256))));
    preview.hidden = false;
    preview.focus();
  }
  return h('tr', { role: 'row' },
    h('th', { role: 'rowheader', scope: 'row', title }, h('span', { class: 'eval-model-name', title }, title),
      h('small', {}, model.export_name && `${checkpointLabel(model)} · `, device),
      h('small', {}, h('time', { datetime: recorded_at }, new Date(recorded_at).toLocaleString('ja-JP')))),
    cell('Perplexity', p, () => [evalPerplexity(p), `loss ${fmtLoss(p.val_loss)} · ${p.batches} 窓 / ${p.tokens} tokens`]),
    cell('DPO 勝率', d, () => [fmtPercent(d.win_rate), `${d.wins} / ${d.total} · ${fmtLoss(d.mean_margin)}`]),
    cell('GRPO 算数正答率', g, () => [fmtPercent(g.accuracy), `${g.correct} / ${g.total}`]),
    h('td', { role: 'cell', 'data-label': '採点プレビュー' }, h('button', { class: 'btn', type: 'button', onclick: showDetails, 'aria-controls': 'eval-preview',
      'aria-label': action + ' ' + title }, action)));
}

function bindEvaluation() {
  const select = $('#eval-model');
  const error = $('#eval-error');
  const rows = $('#eval-rows');
  const results = $('#eval-results');
  const preview = $('#eval-preview');
  const exportStatus = $('#eval-export-status');
  // Keep the table semantics when the narrow layout uses block and grid display.
  $('#eval-results table').setAttribute('role', 'table');
  rows.setAttribute('role', 'rowgroup');
  function renderHistory() {
    rows.replaceChildren(...evalHistory.map(evaluationRow));
    results.hidden = !evalHistory.length;
    preview.replaceChildren();
    preview.hidden = true;
    exportStatus.textContent = '';
  }
  function reloadHistory() {
    evalHistory = loadEvalHistory();
    evalStorageStatus = '';
    renderHistory();
  }
  reloadHistory();
  window.addEventListener('storage', (event) => {
    if (event.key !== null && event.key !== EVAL_HISTORY_KEY && event.key !== EVAL_CLEARED_KEY
      && !event.key.startsWith(EVAL_ITEM_PREFIX) && !event.key.startsWith(EVAL_CLEAR_PREFIX)) return;
    reloadHistory();
    syncEvaluation();
  });
  $('#eval-copy').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    exportStatus.textContent = '';
    try {
      await navigator.clipboard.writeText(formatEvalMarkdown(evalHistory));
      exportStatus.textContent = 'Markdown をコピーしました。';
    } catch {
      exportStatus.textContent = 'Markdown をコピーできませんでした。';
    } finally {
      button.disabled = false;
    }
  });
  $('#eval-download').addEventListener('click', () => {
    try {
      downloadEvalCsv(evalHistory);
      exportStatus.textContent = 'CSV のダウンロードを開始しました。';
    } catch {
      exportStatus.textContent = 'CSV をダウンロードできませんでした。';
    }
  });
  $('#eval-refresh').addEventListener('click', refreshModels);
  select.addEventListener('change', () => {
    select.dataset.chosen = select.value;
    error.textContent = '';
    syncEvaluation();
  });
  $('#eval-clear').addEventListener('click', () => {
    clearEvalHistory();
    renderHistory();
    error.textContent = '';
    syncEvaluation();
    ($('#eval-submit').disabled ? $('#eval-refresh') : $('#eval-submit')).focus();
  });
  $('#eval-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    if ($('#eval-submit').disabled) return;
    const c = chatModels().find((item) => ckptKey(item) === select.value);
    const body = c.manifest ? { export_name: c.manifest.export_name } : { run_id: c.run_id, which: c.which };
    body.val_batches = $('#eval-batches').valueAsNumber;
    evaluating = true;
    error.textContent = '';
    syncEvaluation();
    try {
      const result = await api('/api/eval', { body });
      if (!validEvalResult(result)) throw new Error('評価結果の形式が不正です。');
      const entry = { ...result, recorded_at: new Date().toISOString() };
      appendEvalHistory(entry);
      renderHistory();
    } catch (err) {
      const message = err.status === 409 ? 'GPU は使用中です。' : err.message;
      error.textContent = message + ' 「評価を実行」で再試行してください。';
    } finally {
      evaluating = false;
      syncEvaluation();
    }
  });
}

/* ================= プロンプト集の比較評価 ================= */

const suiteEl = (id) => $('#eval-suite-' + id);
const evalSuite = {
  revision: 0, catalog: null, running: false, report: null,
  candidates: { checkpoint: new Map(), ollama: new Map() },
  selected: new Map(), pickerKey: '',
};
const suiteTargetId = (target) => target.kind === 'checkpoint'
  ? 'checkpoint:' + ckptKey(target) : 'ollama:' + target.model;
const suiteTargetLabel = (target, label = target.kind === 'checkpoint' ? checkpointLabel(target) : target.model) =>
  (target.kind === 'checkpoint' ? 'チェックポイント · ' : 'Ollama · ') + label;

function suiteMessage(id, message) {
  const el = suiteEl(id);
  if (el.textContent !== message) el.textContent = message;
}

function syncSuiteTargets() {
  const picker = suiteEl('target');
  const candidates = evalSuite.candidates;
  const groups = Object.entries(candidates).map(([kind, entries]) => [kind, [...entries]]);
  const key = JSON.stringify(groups);
  if (key !== evalSuite.pickerKey) {
    const previous = picker.value;
    picker.replaceChildren(h('option', { value: '' }, 'モデルを選択'),
      ...groups.filter(([, entries]) => entries.length).map(([kind, entries]) =>
        h('optgroup', { label: kind === 'checkpoint' ? 'チェックポイント' : 'Ollama' },
          entries.map(([id, { label }]) => h('option', { value: id }, label)))));
    picker.value = candidates.checkpoint.has(previous) || candidates.ollama.has(previous) ? previous : '';
    evalSuite.pickerKey = key;
  }
  picker.disabled = !candidates.checkpoint.size && !candidates.ollama.size;
  suiteEl('add').disabled = !picker.value;
  suiteEl('targets').hidden = !evalSuite.selected.size;
  const limit = evalSuite.catalog?.limits.max_targets;
  suiteMessage('target-count', `選択済み ${evalSuite.selected.size}${limit ? ` / ${limit}` : ''} 件`);
}

function removeSuiteTarget(id) {
  const item = evalSuite.selected.get(id);
  const focused = document.activeElement === item.remove;
  const items = [...evalSuite.selected.values()];
  const index = items.indexOf(item);
  const neighbor = items[index + 1] ?? items[index - 1];
  evalSuite.selected.delete(id);
  item.row.remove();
  syncSuiteTargets();
  if (focused) (neighbor?.remove ?? (suiteEl('target').disabled ? suiteEl('refresh') : suiteEl('target'))).focus();
}

function updateSuiteCandidates(kind, entries) {
  const candidates = new Map(entries.map((entry) => [suiteTargetId(entry.target), entry]));
  evalSuite.candidates[kind] = candidates;
  const vanished = [...evalSuite.selected].filter(([id, item]) => item.target.kind === kind && !candidates.has(id));
  for (const [id] of vanished) removeSuiteTarget(id);
  for (const [id, item] of evalSuite.selected) {
    const entry = candidates.get(id);
    if (entry && item.label !== entry.label) {
      item.label = entry.label;
      item.name.textContent = suiteTargetLabel(entry.target, entry.label);
      item.remove.setAttribute('aria-label', `${entry.label} を除去`);
    }
  }
  if (vanished.length) {
    const labels = vanished.map(([, item]) => item.label).join('、');
    suiteMessage(kind === 'checkpoint' ? 'checkpoints-removed' : 'ollama-removed',
      `一覧から消えたモデルを選択から外しました（${labels}）。`);
  }
  syncSuiteTargets();
}

function syncEvalSuiteCheckpoints(load) {
  if (load.status === 'rejected') {
    suiteMessage('checkpoints-status', `チェックポイント一覧を取得できませんでした。「一覧を更新」で再試行できます。 ${load.reason?.message ?? load.reason}`);
    return;
  }
  const entries = state.checkpoints.filter((c) => ['latest', 'best'].includes(c.which))
    .map((c) => ({ target: { kind: 'checkpoint', run_id: c.run_id, which: c.which }, label: checkpointLabel(c) }));
  updateSuiteCandidates('checkpoint', entries);
  suiteMessage('checkpoints-status', entries.length ? `チェックポイント ${entries.length} 件` : '評価できるチェックポイントがありません。');
}

function syncSuiteSource() {
  const kind = suiteEl('source').value;
  for (const [source, input] of [['preset', 'preset'], ['jsonl', 'jsonl'], ['cases', 'cases']]) {
    suiteEl('source-' + source).hidden = source !== kind;
    suiteEl(input).disabled = source !== kind || (source === 'preset' && !evalSuite.catalog?.presets.length);
  }
  const preset = evalSuite.catalog?.presets.find(({ name }) => name === suiteEl('preset').value);
  suiteMessage('preset-info', preset?.description ?? '');
}

function setSuiteCatalog(catalog) {
  const requiredLimits = ['max_targets', 'max_cases', 'max_prompt_chars', 'max_pattern_chars', 'max_tokens', 'max_jsonl_bytes'];
  if (!Array.isArray(catalog?.presets)
    || !catalog.presets.every((preset) => typeof preset?.name === 'string' && preset.name)
    || !requiredLimits.every((key) => Number.isSafeInteger(catalog.limits?.[key]) && catalog.limits[key] > 0)) {
    throw new Error('カタログの応答形式が不正です。');
  }
  const previous = suiteEl('preset').value;
  const before = evalSuite.catalog?.presets;
  evalSuite.catalog = catalog;
  if (JSON.stringify(before) !== JSON.stringify(catalog.presets)) {
    suiteEl('preset').replaceChildren(...(catalog.presets.length
      ? catalog.presets.map(({ name, label, case_count }) => h('option', { value: name }, `${label}（${case_count} 件）`))
      : [h('option', { value: '' }, 'プリセットなし')]));
    const preferred = previous || 'basic-qa';
    if (catalog.presets.some(({ name }) => name === preferred)) suiteEl('preset').value = preferred;
  }
  const limits = catalog.limits;
  suiteEl('tokens').max = limits.max_tokens;
  suiteMessage('token-label', `最大生成トークン数（1〜${limits.max_tokens}）`);
  suiteMessage('cases-info', `1〜${limits.max_cases} 件。プロンプトは ${fmtInt(limits.max_prompt_chars)} 文字まで、正規表現は ${fmtInt(limits.max_pattern_chars)} 文字まで。`);
  suiteMessage('jsonl-info', `UTF-8 で1行に1ケース。最大 ${limits.max_cases} 件、${fmtBytes(limits.max_jsonl_bytes)} まで。`);
  suiteMessage('catalog-status', previous && previous !== suiteEl('preset').value
    ? '以前のプリセットは一覧にありません。選択を確認してください。' : '');
  syncSuiteSource();
  syncSuiteTargets();
}

function refreshEvalSuiteLists() {
  const revision = ++evalSuite.revision;
  suiteMessage('catalog-status', 'ケース集と入力上限を読み込み中…');
  suiteMessage('ollama-status', 'Ollama の接続を確認中…');
  async function load(path, status, apply) {
    try {
      const data = await api(path);
      if (revision === evalSuite.revision) apply(data);
    } catch (error) {
      if (revision === evalSuite.revision) {
        suiteMessage(status, `${status === 'catalog-status' ? 'ケース集と入力上限' : 'Ollama のモデル一覧'}を取得できませんでした。「一覧を更新」で再試行できます。 ${error.message}`);
        if (status === 'catalog-status' && !evalSuite.catalog) {
          suiteEl('preset').replaceChildren(h('option', { value: '' }, '取得できませんでした'));
        }
      }
    }
  }
  return Promise.all([
    load('/api/eval-suite/presets', 'catalog-status', setSuiteCatalog),
    load('/api/ollama/status', 'ollama-status', (data) => {
      if (typeof data?.available !== 'boolean' || !Array.isArray(data.models)
        || !data.models.every((model) => typeof model?.name === 'string' && model.name.trim())) {
        throw new Error('モデル一覧の応答形式が不正です。');
      }
      if (!data.available) {
        // 接続障害では選択を保持し、起動後にそのまま再試行できるようにする。
        suiteMessage('ollama-status', `Ollama に接続できません。未起動の場合は ollama serve で起動し、「一覧を更新」を押してください。${data.error ? ' ' + data.error : ''}`);
        return;
      }
      const entries = data.models.map(({ name }) => {
        const model = name.trim();
        return { target: { kind: 'ollama', model }, label: model };
      });
      updateSuiteCandidates('ollama', entries);
      suiteMessage('ollama-status', entries.length ? `Ollama ${evalSuite.candidates.ollama.size} 件` : 'Ollama に登録されたモデルがありません。');
    }),
  ]);
}

function suiteFieldError(field, message = '') {
  const id = { source: suiteEl('source').value, target: 'target', tokens: 'tokens' }[field];
  suiteEl(id).setAttribute('aria-invalid', String(Boolean(message)));
  suiteMessage(field + '-error', message);
  return null;
}

function addSuiteTarget() {
  const id = suiteEl('target').value;
  const entry = evalSuite.candidates.checkpoint.get(id) ?? evalSuite.candidates.ollama.get(id);
  if (!entry) return;
  if (evalSuite.selected.has(id)) return suiteFieldError('target', 'このモデルは追加済みです。');
  const limit = evalSuite.catalog?.limits.max_targets;
  if (!limit) return suiteFieldError('target', '入力上限を取得してください。「一覧を更新」で再試行できます。');
  if (evalSuite.selected.size >= limit) return suiteFieldError('target', `モデルは ${limit} 件まで選べます。`);
  const name = h('span', null, suiteTargetLabel(entry.target, entry.label));
  const remove = h('button', { class: 'btn', type: 'button', 'aria-label': `${entry.label} を除去`,
    onclick: () => { removeSuiteTarget(id); suiteFieldError('target'); } }, '除去');
  const row = h('li', null, name, remove);
  evalSuite.selected.set(id, { ...entry, name, remove, row });
  suiteEl('targets').append(row);
  suiteFieldError('target');
  syncSuiteTargets();
}

function readEvalSuite() {
  const catalog = evalSuite.catalog;
  if (!catalog) return null;
  const { limits } = catalog;
  const targets = [...evalSuite.selected.values()].map(({ target }) => target);
  let valid = true;
  if (!targets.length || targets.length > limits.max_targets) {
    suiteFieldError('target', `モデルを 1〜${limits.max_targets} 件追加してください。`);
    valid = false;
  }
  const max_tokens = suiteEl('tokens').valueAsNumber;
  if (!Number.isInteger(max_tokens) || max_tokens < 1 || max_tokens > limits.max_tokens) {
    suiteFieldError('tokens', `1〜${limits.max_tokens} の整数を入力してください。`);
    valid = false;
  }
  const kind = suiteEl('source').value;
  const input = suiteEl(kind).value;
  let source;
  if (kind === 'preset') {
    if (!catalog.presets.some(({ name }) => name === input)) return suiteFieldError('source', 'プリセットを選択してください。');
    source = { kind, name: input };
  } else if (kind === 'jsonl') {
    if (!input.trim() || [...input].length > 512) {
      return suiteFieldError('source', 'data/ からの相対パスを 512 文字以内で入力してください。');
    }
    source = { kind, path: input };
  } else {
    let cases;
    try { cases = JSON.parse(input); } catch { /* 入力欄のエラーとして通知 */ }
    if (!Array.isArray(cases)) return suiteFieldError('source', 'ケースを JSON 配列で入力してください。');
    if (!cases.length || cases.length > limits.max_cases) {
      return suiteFieldError('source', `ケースを 1〜${limits.max_cases} 件入力してください。`);
    }
    const ids = new Set();
    for (const [index, item] of cases.entries()) {
      const prefix = `ケース ${index + 1} 件目`;
      if (typeof item?.id === 'string') {
        if (ids.has(item.id)) return suiteFieldError('source', `${prefix}の ID が重複しています。`);
        ids.add(item.id);
      }
      if (typeof item?.prompt === 'string' && (!item.prompt.trim() || [...item.prompt].length > limits.max_prompt_chars)) {
        return suiteFieldError('source', `${prefix}のプロンプトを 1〜${limits.max_prompt_chars} 文字で入力してください。`);
      }
      if (typeof item?.rule?.pattern === 'string' && [...item.rule.pattern].length > limits.max_pattern_chars) {
        return suiteFieldError('source', `${prefix}の正規表現は ${limits.max_pattern_chars} 文字までです。`);
      }
    }
    source = { kind, cases };
  }
  return valid ? { targets, source, max_tokens, chat: suiteEl('chat').checked } : null;
}

function renderEvalSuite(result) {
  const targets = result.targets.map((target) => ({ ...target, label: suiteTargetLabel(target) }));
  const summary = targets.map(({ label, summary }) => h('tr', { role: 'row' },
    h('th', { scope: 'row', role: 'rowheader' }, label),
    [
      ['合格率', fmtPercent(summary.pass_rate)],
      ['合格 / 全件', `${summary.passed} / ${summary.total}`],
      ['不合格', summary.failed],
      ['エラー', summary.errors],
    ].map(([heading, value]) => h('td', { role: 'cell', 'data-label': heading }, String(value)))));
  const cases = result.cases.map(({ id, prompt, rule, answers }) => {
    const byId = new Map(answers.map((answer) => [answer.target_id, answer]));
    return h('article', { class: 'suite-case stack' },
      h('h4', null, id),
      h('dl', { class: 'suite-case-spec' },
        h('dt', null, 'プロンプト'), h('dd', null, prompt),
        h('dt', null, '採点ルール'), h('dd', null, h('code', null, JSON.stringify(rule)))),
      h('ul', { class: 'suite-answers', 'data-count': targets.length, 'aria-label': `${id} のモデル別回答` },
        targets.map((target) => {
          const answer = byId.get(target.id);
          const failed = answer.status === 'fail';
          const error = answer.status === 'error';
          return h('li', null, h('h5', null, target.label),
            h('p', { class: 'suite-verdict', 'data-verdict': answer.status }, error ? 'エラー' : failed ? '不合格' : '合格'),
            error ? h('p', { class: 'suite-answer' }, `${answer.error.code} · ${answer.error.message}`)
              : h('pre', { class: 'suite-answer' }, answer.text),
            !error && !answer.text.trim() ? h('p', { class: 'hint' }, '回答が空欄です。') : null);
        })));
  });
  suiteEl('summary').replaceChildren(...summary);
  suiteEl('details').replaceChildren(...cases);
}

function showEvalSuiteReport(report) {
  evalSuite.report = report;
  suiteEl('results').hidden = suiteEl('json').disabled = suiteEl('markdown').disabled = !report;
  if (report) {
    suiteEl('summary-scroll').scrollLeft = 0;
  } else {
    suiteEl('summary').replaceChildren();
    suiteEl('details').replaceChildren();
  }
}

function showEvalSuiteError(error, body) {
  const box = suiteEl('error');
  const messages = {
    409: 'GPU は使用中です。処理の終了を待ってから再試行してください。',
    422: '入力内容を修正してから再試行してください。',
    502: 'Ollama の応答に問題がありました。モデルと Ollama の状態を確認してから再試行してください。',
    503: 'Ollama に接続できないか、応答がタイムアウトしました。起動状態を確認してから再試行してください。',
  };
  if (!messages[error.status]) {
    box.replaceChildren(errorNotice(error));
    return;
  }
  box.replaceChildren(h('strong', null, messages[error.status]), h('p', null, error.message));
  if (error.status !== 422) return;
  const groups = { targets: 'target', max_tokens: 'tokens', source: 'source' };
  for (const [path, message] of Object.entries(error.fields ?? {})) {
    const field = groups[path.split('.')[0]];
    if (field && (field !== 'source' || suiteEl('source').value === body.source.kind)) suiteFieldError(field, message);
  }
  if (!Object.keys(error.fields ?? {}).length && suiteEl('source').value === body.source.kind
    && /JSONL|preset|regex/i.test(error.message)) suiteFieldError('source', error.message);
}

async function submitEvalSuite(event) {
  event.preventDefault();
  if (evalSuite.running) return;
  suiteEl('error').replaceChildren();
  for (const field of ['target', 'source', 'tokens']) suiteFieldError(field);
  if (!evalSuite.catalog) {
    suiteEl('error').textContent = 'ケース集と入力上限を取得してください。「一覧を更新」で再試行できます。';
    return;
  }
  const body = readEvalSuite();
  if (!body) return;
  evalSuite.running = true;
  showEvalSuiteReport(null);
  suiteEl('form').setAttribute('aria-busy', 'true');
  suiteEl('submit').setAttribute('aria-disabled', 'true');
  suiteMessage('status', '比較評価を実行中です…');
  try {
    const report = await api('/api/eval-suite', { body });
    if (!report?.result?.targets?.length || !report.result.cases?.length || typeof report.markdown !== 'string') {
      throw new Error('比較評価結果の形式が不正です。');
    }
    renderEvalSuite(report.result);
    showEvalSuiteReport(report);
    suiteMessage('status', `比較評価が完了しました。モデル ${report.result.targets.length} 件、ケース ${report.result.cases.length} 件。`);
  } catch (error) {
    suiteMessage('status', '');
    showEvalSuiteError(error, body);
  } finally {
    evalSuite.running = false;
    suiteEl('form').setAttribute('aria-busy', 'false');
    suiteEl('submit').setAttribute('aria-disabled', 'false');
  }
}

function downloadEvalSuite(format) {
  if (!evalSuite.report) return;
  const { result, markdown } = evalSuite.report;
  if (format === 'json') downloadText(JSON.stringify(result, null, 2), 'application/json;charset=utf-8', 'eval-suite.json');
  else downloadText(markdown, 'text/markdown;charset=utf-8', 'eval-suite.md');
}

function bindEvalSuite() {
  suiteEl('refresh').addEventListener('click', () => { refreshCheckpoints(); refreshEvalSuiteLists(); });
  suiteEl('target').addEventListener('change', () => { suiteFieldError('target'); syncSuiteTargets(); });
  suiteEl('add').addEventListener('click', addSuiteTarget);
  suiteEl('source').addEventListener('change', () => {
    for (const id of ['preset', 'jsonl', 'cases']) suiteEl(id).setAttribute('aria-invalid', 'false');
    suiteFieldError('source');
    syncSuiteSource();
  });
  suiteEl('preset').addEventListener('change', () => { suiteFieldError('source'); syncSuiteSource(); });
  for (const id of ['jsonl', 'cases']) suiteEl(id).addEventListener('input', () => suiteFieldError('source'));
  suiteEl('tokens').addEventListener('input', () => suiteFieldError('tokens'));
  suiteEl('form').addEventListener('submit', submitEvalSuite);
  suiteEl('json').addEventListener('click', () => downloadEvalSuite('json'));
  suiteEl('markdown').addEventListener('click', () => downloadEvalSuite('markdown'));
  syncSuiteSource();
}

function bindExport() {
  bindBenchmark();
  const form = $('#export-form');
  const name = $('#f-export_name');
  const status = $('#export-status');
  const errorBox = $('#export-error');
  const reload = $('#export-refresh');
  const fields = $('fieldset', form);
  const clear = () => {
    clearFormErrors('export');
    name.setAttribute('aria-describedby', 'export-hint');
  };
  const invalid = (message) => {
    showFieldErrors({ export_name: message });
    announce(message);
  };
  exportOptions();
  name.addEventListener('input', () => { exportEdited = Boolean(name.value); clear(); });
  for (const select of $$('select', form)) select.addEventListener('change', () => {
    clear();
    if (select.id === 'export-format') exportOptions();
    else suggestExport();
  });
  reload.addEventListener('click', async () => {
    if (reload.getAttribute('aria-disabled') === 'true') return;
    reload.setAttribute('aria-disabled', 'true');
    try { await refreshModels(); }
    finally { reload.removeAttribute('aria-disabled'); }
  });
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (fields.disabled || reload.getAttribute('aria-disabled') === 'true') return;
    clear();
    status.textContent = '';
    $('#export-result').replaceChildren();
    if (!RUN_ID.test(name.value)) return invalid('半角英数字、ハイフン、アンダースコアの 1〜80 文字で入力してください。');
    const [run_id, which] = $('#export-ckpt').value.split('/');
    const body = { run_id, which, format: $('#export-format').value, precision: $('#export-precision').value, export_name: name.value };
    const origin = document.activeElement;
    fields.disabled = true;
    reload.setAttribute('aria-disabled', 'true');
    form.setAttribute('aria-busy', 'true');
    status.textContent = 'CPU で書き出し中…';
    try {
      const result = await api('/api/export', { body });
      status.textContent = `${result.export_name} を書き出しました。`;
      $('#export-result').replaceChildren(exportSummary(result));
      refreshModels();
    } catch (error) {
      status.textContent = '';
      if (error.status === 409 && error.message.startsWith('export already exists:')) {
        fields.disabled = false;
        invalid('同じ出力名が使われています。別の名前を入力してください。');
      } else if (error.status === 0) {
        errorBox.replaceChildren(notice({ title: '通信に失敗しました', text: '接続が戻ったら、一覧を更新して書き出し結果を確認してください。' }));
      } else {
        errorBox.replaceChildren(errorNotice(error));
      }
    } finally {
      form.setAttribute('aria-busy', 'false');
      fields.disabled = !$('#export-ckpt').value || Boolean($('#export-source .notice-error'));
      reload.removeAttribute('aria-disabled');
      if (form.contains(origin) && document.activeElement === document.body && currentTab() === 'inspector') {
        origin.focus({ preventScroll: true });
      }
    }
  });
}

/* ================= Model Inspector ================= */

const presetConfig = (name) => state.env?.presets?.[name] ?? FALLBACK_PRESETS[name];

/** model.py の重み構成に基づくパラメータ数。重み共有時は出力層を二重に数えない。 */
function breakdown(c) {
  const headDim = Math.floor(c.d_model / c.n_heads);
  const kvWidth = c.n_kv_heads * headDim;
  const hidden = 64 * Math.floor((8 * c.d_model + 191) / 192);
  const embedding = c.vocab_size * c.d_model;
  const head = c.tie_weights ? 0 : embedding;
  const attention = c.n_layers * (c.d_model * (c.d_model + 2 * kvWidth) + c.d_model * c.d_model);
  const feedforward = c.n_layers * 3 * c.d_model * hidden;
  const norm = (2 * c.n_layers + 1) * c.d_model;
  const total = embedding + head + attention + feedforward + norm;
  return {
    headDim,
    hidden,
    embedding,
    head,
    attention,
    feedforward,
    norm,
    total,
    trainBytes: total * 16,
    weightBytes: total * 4,
    kvBytes: 4 * c.context_len * c.n_layers * c.n_kv_heads * headDim,
  };
}

function inspectorSelection() {
  const key = $('#insp-ckpt').value;
  const ckpt = state.checkpoints.find((c) => ckptKey(c) === key);
  if (ckpt) return { name: key, preset: null, config: ckpt.config };
  if (!$('#panel-inspector input[name="model"]:checked')) $('#panel-inspector input[name="model"][value="nano"]').checked = true;
  const preset = $('#panel-inspector input[name="model"]:checked').value;
  const input = $('#insp-vocab');
  const raw = input.value.trim();
  const vocab = /^(\d+|\d{1,3}(,\d{3})+)$/.test(raw) ? Number(raw.replaceAll(',', '')) : NaN;
  const valid = Number.isSafeInteger(vocab) && vocab >= 1;
  input.setAttribute('aria-invalid', String(!valid));
  return { name: preset, preset, config: { ...presetConfig(preset), ...(valid ? { vocab_size: vocab } : {}) } };
}

function meter(label, value, total, text) {
  const ratio = value / total;
  const bar = h('i');
  bar.style.transform = `scaleX(${Math.min(1, ratio)})`;
  return h('div', { class: 'meter', 'data-over': String(ratio > 1), 'data-zero': value === 0 ? 'true' : null },
    h('div', { class: 'meter-head' }, h('span', null, label), h('span', null, `${text} (${fmtPercent(ratio)})${ratio > 1 ? ' 容量超過' : ''}`)),
    h('div', { class: 'meter-track', 'aria-hidden': 'true' }, bar),
  );
}

/** テンソル形状の表記。数値は他の表示と同じ桁区切りにする。 */
const shape = (...dims) => `[${dims.map((d) => (typeof d === 'number' ? fmtInt(d) : d)).join(', ')}]`;

/* ---------- アーキテクチャ図 ---------- */

function renderArch(c, p) {
  const io = shape('B', 'T', c.d_model);
  const focused = document.activeElement?.closest?.('#arch [data-key]')?.dataset.key;

  const node = (id, key, title, detail, extra) => h('button', {
    type: 'button',
    class: extra ? 'node node-merge' : 'node',
    'data-node': id,
    'data-key': key,
    'aria-pressed': String(state.node === id),
    'aria-controls': 'node-detail',
    onclick: () => selectNode(id, key),
  }, h('b', null, title), h('small', null, detail), extra);
  const wire = (text) => h('div', { class: text ? 'wire wire-shape' : 'wire' }, text ? h('code', { class: 'shape' }, text) : null);
  const endpoint = (label, dims) => h('p', { class: 'endpoint' }, h('span', null, label), h('code', null, dims));

  // 残差 1 組: 分岐 → RMSNorm → サブレイヤー → 合流 (+)。右側の線が x のバイパス。
  const unit = (side, sublayer, subId, subTitle, subDetail) => h('div', { class: 'res-unit' },
    h('div', { class: 'res-body' },
      h('div', { class: 'tap' }, h('span', null, 'x を分岐')),
      node('norm', `norm-${side}`, 'Pre-RMSNorm', `${sublayer} の前、幅 ${fmtInt(c.d_model)}`),
      wire(),
      node(subId, subId, subTitle, subDetail),
      wire(`Δ ${io}`),
    ),
    h('div', { class: 'merge' },
      node('residual', `residual-${side}`, `残差接続 (${sublayer} 側)`, `x + ${sublayer}(RMSNorm(x))`,
        h('span', { class: 'plus', 'aria-hidden': 'true' }, icon('plus'))),
      h('span', { class: 'elbow', 'aria-hidden': 'true' }),
    ),
  );

  $('#arch').replaceChildren(
    h('ul', { class: 'dims', 'aria-label': '形状の記号' },
      h('li', null, 'B = バッチ数'),
      h('li', null, `T = 系列長 (最大 ${fmtInt(c.context_len)})`),
      h('li', null, `d = ${fmtInt(c.d_model)}`),
      h('li', null, `V = ${fmtInt(c.vocab_size)}`),
    ),
    h('div', { class: 'arch' },
      endpoint('入力トークン ID', shape('B', 'T')),
      wire(),
      node('embed', 'embed', 'Token Embedding', `${fmtInt(c.vocab_size)} × ${fmtInt(c.d_model)}`),
      wire(io),
      h('div', { class: 'repeat' },
        h('p', null, `Transformer Block × ${fmtInt(c.n_layers)}`),
        unit('attn', 'Attention', 'attn', 'GQA Self-Attention + RoPE',
          `Q ${fmtInt(c.n_heads)} / KV ${fmtInt(c.n_kv_heads)} ヘッド、head_dim ${fmtInt(p.headDim)}、θ\u00A0${fmtInt(c.rope_theta)}`),
        wire(io),
        unit('ff', 'SwiGLU', 'ffn', 'SwiGLU Feed-Forward',
          `${fmtInt(c.d_model)} → ${fmtInt(p.hidden)} → ${fmtInt(c.d_model)}`),
      ),
      wire(io),
      node('final_norm', 'final_norm', 'Final RMSNorm', `出力前の正規化、幅 ${fmtInt(c.d_model)}`),
      wire(io),
      node('head', 'head', 'LM Head', c.tie_weights ? `Embedding と重み共有、context ${fmtInt(c.context_len)}` : `独立した重み、context ${fmtInt(c.context_len)}`),
      wire(),
      endpoint('次トークン logits', shape('B', 'T', c.vocab_size)),
    ),
  );
  if (focused) $(`#arch [data-key="${focused}"]`)?.focus({ preventScroll: true });
}

/* ---------- 層の解説 (内容は model.py の実装に対応) ---------- */

/** GQA の共有関係。大きな構成では先頭だけを描き、残りは数で示す。 */
function gqaFigure(c, p) {
  const ratio = c.n_heads / c.n_kv_heads;
  const groups = Math.min(c.n_kv_heads, 8);
  const perGroup = Math.min(ratio, 8);
  const mhaBytes = p.kvBytes * ratio;
  return h('div', null,
    h('ul', { class: 'gqa', 'aria-label': `K/V ヘッド 1 本を Q ヘッド ${ratio} 本が共有` },
      Array.from({ length: groups }, (_, g) => h('li', null,
        h('span', { class: 'gqa-kv' }, `KV ${g + 1}`),
        h('span', { class: 'gqa-q' },
          Array.from({ length: perGroup }, (__, i) => h('span', null, `Q${g * ratio + i + 1}`)),
          ratio > perGroup ? h('span', null, `ほか ${fmtInt(ratio - perGroup)}`) : null,
        ),
      )),
    ),
    c.n_kv_heads > groups ? h('p', { class: 'detail-note' }, `ほか ${fmtInt(c.n_kv_heads - groups)} グループ`) : null,
    h('p', { class: 'detail-note' }, `KV キャッシュ / 1 系列 (BF16、${fmtInt(c.context_len)} トークン分)`),
    meter(`この構成 (KV ${fmtInt(c.n_kv_heads)} ヘッド)`, p.kvBytes, mhaBytes, fmtBytes(p.kvBytes)),
    meter(`MHA の場合 (KV ${fmtInt(c.n_heads)} ヘッド)`, mhaBytes, mhaBytes, fmtBytes(mhaBytes)),
    h('p', { class: 'detail-note' }, ratio > 1 ? `削減率 ${fmtPercent(1 - 1 / ratio)}` : '削減はありません'),
  );
}

function swigluFigure(c, p) {
  const box = (title, detail) => h('span', { class: 'flow-box' }, h('b', null, title), h('small', null, detail));
  const down = () => h('span', { class: 'flow-arrow', 'aria-hidden': 'true' }, icon('down'));
  const up = `${fmtInt(c.d_model)} → ${fmtInt(p.hidden)}`;
  return h('div', { class: 'flow' },
    box('x', `${fmtInt(c.d_model)} 次元`),
    down(),
    h('div', { class: 'flow-lanes' },
      h('div', null, box('W_gate', up), down(), box('SiLU', 'ゲートの開き具合')),
      h('div', null, box('W_up', up), down(), box('そのまま', '通したい値')),
    ),
    down(),
    box('⊙ 要素ごとの積', `${fmtInt(p.hidden)} 次元`),
    down(),
    box('W_down', `${fmtInt(p.hidden)} → ${fmtInt(c.d_model)}`),
  );
}

const NODE_INFO = {
  embed: (c, p) => ({
    title: 'Token Embedding',
    impl: 'model.py / Transformer.embed',
    what: `トークン ID を行番号として、${fmtInt(c.vocab_size)} 行の学習可能な表から ${fmtInt(c.d_model)} 次元のベクトルを 1 本ずつ取り出します。`,
    shapes: [['入力 ids', shape('B', 'T')], ['重み E', shape(c.vocab_size, c.d_model)], ['出力 x', shape('B', 'T', c.d_model)]],
    formulas: ['x = E[ids]', `E ∈ ℝ^(${fmtInt(c.vocab_size)} × ${fmtInt(c.d_model)})、初期値は N(0, 0.02²)`],
    why: [
      'ID の大小には意味がないため、そのままでは計算に使えません。学習されるベクトルに置き換えることで、使われ方の似たトークンを近い向きに配置できるようになります。',
      '位置の情報はここでは足しません。Attention の中で、RoPE が Q と K を回転させて与えます。',
      c.tie_weights ? 'この表 E は LM Head の重みとしても使います (Weight Tying)。' : 'このモデルは LM Head と重みを共有しません。',
    ],
    params: [['合計 (V × d)', p.embedding]],
    note: `FP32 の重みで ${fmtBytes(p.embedding * 4)} です。`,
  }),

  norm: (c) => ({
    title: 'Pre-RMSNorm',
    impl: 'model.py / RMSNorm (Block.before_attn, Block.before_ff)',
    what: 'Attention と SwiGLU の直前で、各トークンのベクトルを二乗平均平方根 (RMS) が約 1 になるように揃え、次元ごとの学習重み w を掛けます。',
    shapes: [['入力 x', shape('B', 'T', c.d_model)], ['トークンごとの RMS', shape('B', 'T', 1)], ['重み w', shape(c.d_model)], ['出力', shape('B', 'T', c.d_model)]],
    formulas: ['RMSNorm(x) = x / √(mean(x²) + 1e-6) ⊙ w', `mean は最後の次元 (${fmtInt(c.d_model)} 個) について計算`],
    figure: ['数値例 (2 次元、w = 1)', h('div', { class: 'equations' },
      h('code', null, 'x = [3, −4]'),
      h('code', null, 'RMS = √((9 + 16) / 2) ≈ 3.54'),
      h('code', null, 'x / RMS ≈ [0.85, −1.13]'),
    )],
    why: [
      'LayerNorm から平均の引き算とバイアスを省いた形で、計算とパラメータが少なく済みます。',
      'サブレイヤーの手前に置く Pre-Norm 配置では、残差の本流が正規化を通らずに先へ進めます。深く積んでも勾配が届きやすく、学習が安定します。',
      'BF16 学習でも精度が落ちにくいように、RMS は FP32 で計算し、出力を元の型に戻します。',
    ],
    params: [['1 層あたり (2 × d)', 2 * c.d_model], [`全 ${fmtInt(c.n_layers)} 層合計`, 2 * c.d_model * c.n_layers]],
    note: `出力前の Final RMSNorm (${fmtInt(c.d_model)} 個) は、この合計に含みません。`,
  }),

  attn: (c, p) => {
    const d = c.d_model;
    const kvWidth = c.n_kv_heads * p.headDim;
    const ratio = c.n_heads / c.n_kv_heads;
    const qkv = d * (d + 2 * kvWidth);
    const slowest = 2 * Math.PI * c.rope_theta ** ((p.headDim - 2) / p.headDim);
    return {
      title: 'GQA Self-Attention + RoPE',
      impl: 'model.py / Attention, rotate()',
      what: `各位置が、自分とそれより前のトークンを参照して情報を集めます。${fmtInt(c.n_heads)} 本の Q ヘッドが ${fmtInt(c.n_kv_heads)} 本の K/V ヘッドを分け合います。`,
      shapes: [
        ['入力 x', shape('B', 'T', d)],
        ['qkv 射影', shape('B', 'T', d + 2 * kvWidth)],
        ['Q', shape('B', c.n_heads, 'T', p.headDim)],
        ['K / V', shape('B', c.n_kv_heads, 'T', p.headDim)],
        ['注意の重み (概念上)', shape('B', c.n_heads, 'T', 'T')],
        ['出力', shape('B', 'T', d)],
      ],
      formulas: [
        '[Q, K, V] = x W_qkv',
        `Attention(Q, K, V) = softmax(RoPE(Q) RoPE(K)^T / √${fmtInt(p.headDim)} + Mask) V`,
        'y = Concat(各ヘッドの出力) W_out',
        `θᵢ = ${fmtInt(c.rope_theta)}^(−2i / ${fmtInt(p.headDim)})、i = 0 … ${fmtInt(p.headDim / 2 - 1)}`,
        '位置 m の回転: (aᵢ, bᵢ) → (aᵢ cos mθᵢ − bᵢ sin mθᵢ, bᵢ cos mθᵢ + aᵢ sin mθᵢ)',
        'a と b はヘッドベクトルの前半と後半',
        'Mask: 未来の位置は −∞、それ以外は 0 (因果マスク)',
      ],
      figure: ['ヘッド共有と KV キャッシュ', gqaFigure(c, p)],
      why: [
        ratio > 1
          ? `Q ${fmtInt(c.n_heads)} ヘッドに対し KV を ${fmtInt(c.n_kv_heads)} ヘッドで共有 (${fmtInt(ratio)}:1) することで、推論時の KV キャッシュを 1/${fmtInt(ratio)} に削減します。Q は減らさないので、問いかけの種類は保てます。`
          : `Q と KV が同じ ${fmtInt(c.n_heads)} ヘッドの Multi-Head Attention です。KV キャッシュの削減はありません。`,
        `RoPE は位置を回転角として与えます。Q と K の内積が 2 つの位置の差で決まる形になり、位置用の学習パラメータも不要です。最も速い組は約 6.3 トークン、最も遅い組は約 ${fmtInt(Math.round(slowest))} トークンで 1 周します。`,
        `√${fmtInt(p.headDim)} で割って内積の大きさを抑え、softmax が 1 点に偏って勾配が消えるのを防ぎます。`,
        'PyTorch の scaled_dot_product_attention (SDPA) を使います。逐次生成では、回転後の K と V をキャッシュして再利用します。',
      ],
      params: [['1 層あたり', qkv + d * d], [`全 ${fmtInt(c.n_layers)} 層合計`, p.attention]],
      note: `1 層の内訳: qkv = d × (d + 2 × ${fmtInt(kvWidth)}) = ${fmtInt(qkv)}、out = d × d = ${fmtInt(d * d)}`,
    };
  },

  residual: (c) => ({
    title: '残差接続 (Residual Stream)',
    impl: 'model.py / Block.forward',
    what: 'サブレイヤーの出力を入力に足し戻します。各層は x を作り直すのではなく、差分 Δ を書き加えます。',
    shapes: [['本流 x', shape('B', 'T', c.d_model)], ['差分 Δ', shape('B', 'T', c.d_model)], ['和 x + Δ', shape('B', 'T', c.d_model)]],
    formulas: ['x ← x + Attention(RMSNorm(x))', 'x ← x + SwiGLU(RMSNorm(x))', '∂(x + f(x)) / ∂x = I + ∂f/∂x'],
    why: [
      `微分に恒等行列 I が残るため、勾配は ${fmtInt(c.n_layers)} 層 (合流点 ${fmtInt(2 * c.n_layers)} か所) を減衰しにくい経路で入力側まで戻れます。これが「勾配の高速道路」です。`,
      '埋め込みから出力まで 1 本の流れを全層で共有するので、前の層が書いた情報を後ろの層がそのまま読めます。',
      `足し算には同じ形状が必要です。そのため、どのサブレイヤーも出力を ${fmtInt(c.d_model)} 次元に揃えます。`,
    ],
    params: [['学習パラメータ (加算のみ)', 0]],
  }),

  ffn: (c, p) => ({
    title: 'SwiGLU Feed-Forward',
    impl: 'model.py / SwiGLU',
    what: `位置ごとに独立して ${fmtInt(c.d_model)} 次元から ${fmtInt(p.hidden)} 次元へ広げ、ゲートで通す量を調整してから元の幅に戻します。トークン間の情報は混ぜません。`,
    shapes: [
      ['入力 x', shape('B', 'T', c.d_model)],
      ['up の出力', shape('B', 'T', 2 * p.hidden)],
      ['gate と value (各)', shape('B', 'T', p.hidden)],
      ['出力', shape('B', 'T', c.d_model)],
    ],
    formulas: [
      'FFN(x) = (SiLU(x W_gate) ⊙ (x W_up)) W_down',
      'SiLU(z) = z · sigmoid(z)',
      `hidden = 64 × ⌈8d / 192⌉ = 64 × ⌈${fmtInt(8 * c.d_model)} / 192⌉ = ${fmtInt(p.hidden)}`,
    ],
    figure: ['3 つの行列の流れ', swigluFigure(c, p)],
    why: [
      '片方の射影をゲートにして、もう片方の値を要素ごとに調整します。同程度の重み数の単純な FFN より性能が出やすく、多くのモダン LLM が採用しています。',
      '中間幅を約 8d/3 にすると、3 行列の重み数 (約 8d²) が、幅 4d の 2 行列 FFN とほぼ同じになります。',
      '中間幅は 64 の倍数に切り上げ、GPU の行列演算で扱いやすい寸法に揃えます。',
      '実装では W_gate と W_up を 1 つの Linear (up) にまとめ、出力を前半と後半に分けます。',
    ],
    params: [['1 層あたり (3 × d × hidden)', 3 * c.d_model * p.hidden], [`全 ${fmtInt(c.n_layers)} 層合計`, p.feedforward]],
    note: `W_gate、W_up、W_down はそれぞれ ${fmtInt(c.d_model * p.hidden)} 個です。`,
  }),

  final_norm: (c) => ({
    title: 'Final RMSNorm',
    impl: 'model.py / Transformer.norm',
    what: '最後の Block を出た本流を、出力射影に渡す前に 1 回だけ正規化します。',
    shapes: [['入力 x', shape('B', 'T', c.d_model)], ['重み w', shape(c.d_model)], ['出力 h', shape('B', 'T', c.d_model)]],
    formulas: ['h = x / √(mean(x²) + 1e-6) ⊙ w'],
    why: [
      `Pre-Norm の本流は正規化されないまま ${fmtInt(c.n_layers)} 層分の差分を足し込むため、出口では値の大きさが揃っていません。`,
      'ここで揃えることで logits のスケールが安定し、softmax が極端に偏るのを抑えます。',
    ],
    params: [['合計 (d)', c.d_model]],
  }),

  head: (c, p) => {
    const matrix = c.vocab_size * c.d_model;
    return {
      title: 'LM Head',
      impl: 'model.py / Transformer.head (tie_weights)',
      what: `各位置の ${fmtInt(c.d_model)} 次元ベクトルを、語彙 ${fmtInt(c.vocab_size)} 個それぞれのスコア (logits) に変換します。`,
      shapes: [['入力 h', shape('B', 'T', c.d_model)], ['重み W_head', shape(c.vocab_size, c.d_model)], ['logits', shape('B', 'T', c.vocab_size)]],
      formulas: [
        c.tie_weights ? 'logits = h E^T (W_head = E)' : 'logits = h W_head^T',
        'P(次トークン) = softmax(logits[:, −1, :])',
      ],
      figure: ['重みの持ち方', h('div', { class: 'tie' },
        h('span', { class: 'flow-box' }, h('b', null, 'Embedding E'), h('small', null, 'ID → ベクトル')),
        h('span', { class: 'tie-link' }, c.tie_weights ? '同じ行列' : '別の行列'),
        h('span', { class: 'flow-box' }, h('b', null, 'W_head'), h('small', null, 'ベクトル → スコア')),
      )],
      why: c.tie_weights
        ? [
          'Weight Tying は、入力の埋め込み表 E を出力にも使う構成です。各 logit は、h とそのトークンの埋め込みとの内積になります。',
          `出力専用の行列を持たないので、パラメータを ${fmtInt(matrix)} 個節約できます。`,
        ]
        : [
          '出力専用の行列を持つので、入力と出力で別々の表現を学べます。',
          `その代わり、共有する構成よりパラメータが ${fmtInt(matrix)} 個多くなります。`,
        ],
      params: c.tie_weights ? [['追加分 (Embedding を共有)', p.head]] : [['合計 (V × d)', p.head]],
      note: c.tie_weights
        ? `節約量: ${fmtInt(matrix)} 個 (FP32 で ${fmtBytes(matrix * 4)})。共有しない場合の合計 ${fmtInt(p.total + matrix)} 個の ${fmtPercent(matrix / (p.total + matrix))} にあたります。`
        : null,
    };
  },
};

function renderDetail() {
  const { c, p } = state.insp;
  const info = NODE_INFO[state.node](c, p);
  const section = (title, ...body) => h('div', { class: 'detail-section' }, h('h3', null, title), ...body);
  const body = h('div', { class: 'detail-body' },
    h('h2', null, info.title),
    h('p', { class: 'impl' }, h('span', null, '対応実装'), h('code', null, info.impl)),
    section('何をしているか', h('p', null, info.what)),
    section('入出力テンソル形状', h('dl', { class: 'shapes' },
      info.shapes.map(([label, value]) => h('div', null, h('dt', null, label), h('dd', null, h('code', null, value)))))),
    section('計算式', h('div', { class: 'equations' }, info.formulas.map((line) => h('code', null, line)))),
    info.figure ? section(...info.figure) : null,
    section('なぜこの設計か', h('ul', { class: 'reasons' }, info.why.map((text) => h('li', null, text)))),
    section('パラメータ数と全体比',
      info.params.map(([label, count]) => meter(label, count, p.total, `${fmtInt(count)} 個`)),
      h('p', { class: 'detail-note' }, `全体比はモデル合計 ${fmtInt(p.total)} 個に対する割合です。`),
      info.note ? h('p', { class: 'detail-note' }, info.note) : null,
    ),
  );
  $('#arch-jump-name').textContent = info.title;
  // 内容が同じ再描画では差し替えず、読み上げの繰り返しを避ける。
  const box = $('#node-detail');
  if (box.textContent !== body.textContent) box.replaceChildren(body);
}

/** 図は作り直さずに選択状態だけを更新し、キーボードフォーカスを保つ。 */
function selectNode(id, key) {
  state.node = id;
  state.nodeKey = key;
  for (const button of $$('#arch [data-node]')) button.setAttribute('aria-pressed', String(button.dataset.node === id));
  renderDetail();
  $('#detail-panel').scrollTop = 0;
}

function renderInspector() {
  const { name, preset, config: c } = inspectorSelection();
  const vocab = $('#insp-vocab');
  vocab.disabled = !preset;
  if (!preset) vocab.value = fmtInt(c.vocab_size);
  const p = breakdown(c);
  $('#arch-title').textContent = `アーキテクチャ: ${name}`;
  state.insp = { c, p };
  renderArch(c, p);
  renderDetail();

  $('#params').replaceChildren(
    h('p', { class: 'total' }, fmtCount(p.total), h('small', null, `${fmtInt(p.total)} 個`)),
    meter('Embedding', p.embedding, p.total, fmtCount(p.embedding)),
    meter('Attention', p.attention, p.total, fmtCount(p.attention)),
    meter('Feed-Forward', p.feedforward, p.total, fmtCount(p.feedforward)),
    meter('RMSNorm', p.norm, p.total, fmtCount(p.norm)),
    c.tie_weights ? '' : meter('LM Head', p.head, p.total, fmtCount(p.head)),
    h('div', { class: 'formula' },
      h('p', null, `Embedding = vocab × d${c.tie_weights ? ' (出力層と共有)' : ''}`),
      h('p', null, 'Attention = L × (d × (d + 2 × KV × head_dim) + d × d)'),
      h('p', null, 'Feed-Forward = L × 3 × d × hidden'),
      h('p', null, 'RMSNorm = (2 × L + 1) × d'),
    ),
  );

  const total = state.env?.vram ?? FALLBACK_VRAM;
  const inference = p.weightBytes + p.kvBytes;
  $('#vram-est').replaceChildren(
    h('p', { class: 'hint' }, state.env?.vram ? `この GPU の ${fmtBytes(total)} に対する割合` : `GPU を検出できないため ${fmtBytes(total)} を基準にした割合`),
    meter('学習時 (重み + 勾配 + Adam)', p.trainBytes, total, fmtBytes(p.trainBytes)),
    meter('推論時 (FP32 重み + BF16 KV)', inference, total, fmtBytes(inference)),
    meter('うち KV キャッシュ / 1 系列', p.kvBytes, total, fmtBytes(p.kvBytes)),
    h('p', { class: 'formula' }, '活性値と一時領域を含まない下限の見積もりです。'),
  );

  const columns = [['モデル'], ['パラメータ'], ['学習時'], ['推論時'], ['context', true], ['d_model', true], ['層', true]];
  $('#compare').replaceChildren(h('table', { class: 'compare-table' },
    h('thead', null, h('tr', null, columns.map(([label, wide]) => h('th', { scope: 'col', class: wide ? 'wide-only' : null }, label)))),
    h('tbody', null, Object.keys(FALLBACK_PRESETS).map((key) => {
      const config = { ...presetConfig(key), vocab_size: preset ? c.vocab_size : presetConfig(key).vocab_size };
      const q = breakdown(config);
      return h('tr', { 'data-current': String(key === preset) },
        h('td', null, h('button', {
          type: 'button',
          class: 'btn btn-small',
          'aria-pressed': String(key === preset),
          onclick: () => choosePreset(key),
        }, key)),
        h('td', null, fmtCount(q.total)),
        h('td', null, fmtBytes(q.trainBytes)),
        h('td', null, fmtBytes(q.weightBytes + q.kvBytes)),
        h('td', { class: 'wide-only' }, fmtInt(config.context_len)),
        h('td', { class: 'wide-only' }, fmtInt(config.d_model)),
        h('td', { class: 'wide-only' }, fmtInt(config.n_layers)),
      );
    })),
  ));
}

function choosePreset(name) {
  $(`#panel-inspector input[name="model"][value="${name}"]`).checked = true;
  $('#insp-ckpt').value = '';
  if (!$('#insp-vocab').value || $('#insp-vocab').disabled) $('#insp-vocab').value = fmtInt(8192);
  renderInspector();
  $(`#compare tr[data-current="true"] button`)?.focus({ preventScroll: true });
}

function bindInspector() {
  // 1 カラム表示では解説が図の下に来るので、相互に移動できるようにする。
  // 下部固定バーの背景用ラッパー (表示の切り替えは CSS)。
  const jump = $('#arch-jump');
  const jumpBar = h('div', { class: 'arch-jump-bar' });
  jump.replaceWith(jumpBar);
  jumpBar.append(jump);
  jump.addEventListener('click', () => {
    const panel = $('#detail-panel');
    panel.scrollIntoView({ block: 'start' });
    panel.focus({ preventScroll: true });
  });
  $('#detail-back').addEventListener('click', () => {
    const button = $(`#arch [data-key="${state.nodeKey}"]`);
    button.scrollIntoView({ block: 'center' });
    button.focus({ preventScroll: true });
  });
  for (const radio of $$('#panel-inspector input[name="model"]')) {
    radio.addEventListener('change', () => {
      $('#insp-ckpt').value = '';
      if ($('#insp-vocab').disabled) $('#insp-vocab').value = fmtInt(8192);
      renderInspector();
    });
  }
  $('#insp-ckpt').addEventListener('change', () => {
    const fromCheckpoint = Boolean($('#insp-ckpt').value);
    for (const radio of $$('#panel-inspector input[name="model"]')) radio.checked = false;
    if (!fromCheckpoint) {
      $('#panel-inspector input[name="model"][value="nano"]').checked = true;
      $('#insp-vocab').value = fmtInt(8192);
    }
    renderInspector();
  });
  $('#insp-vocab').addEventListener('input', renderInspector);
  // 入力中はカーソルを動かさず、確定時にだけカンマ区切りへ整える。
  $('#insp-vocab').addEventListener('change', ({ target }) => {
    if (target.getAttribute('aria-invalid') !== 'true') target.value = fmtInt(Number(target.value.trim().replaceAll(',', '')));
  });
  renderInspector();
}

/* ================= 起動 ================= */

/** Escape: 生成中なら中断、そうでなければ表示中のタブの入力や通知を消す。学習は停止しない。 */
function handleEscape(event) {
  if (event.key !== 'Escape' || event.defaultPrevented || event.isComposing || event.keyCode === 229 ||
      $('dialog[open]')) return;
  if (state.gen) {
    event.preventDefault();
    state.gen.abort();
    return;
  }
  const tab = currentTab();
  const clear = (area) => {
    if (!area.value) return false;
    area.focus();
    area.select();
    // execCommand なら Ctrl+Z で元に戻せる。使えない環境では値を直接消す。
    if (!document.execCommand?.('delete')) area.value = '';
    area.dispatchEvent(new Event('input', { bubbles: true }));
    announce('入力をクリアしました。Ctrl と Z で元に戻せます');
    return true;
  };
  if (tab === 'chat') {
    $('#chat-error').replaceChildren();
    if (clear($('#prompt'))) event.preventDefault();
  } else if (tab === 'tokenizer') {
    if (clear($('#tok-text'))) event.preventDefault();
  } else if (tab === 'training') {
    clearFormErrors();
    if (state.job && state.job.status !== 'running') dismissJob();
  }
}

function init() {
  applyTheme(document.documentElement.dataset.theme);
  $('#theme-toggle').addEventListener('click', () => {
    const theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    applyTheme(theme);
    store.set('slm-theme', theme);
  });
  bindTabs();
  bindRadar();
  bindGlossary();
  bindGuide();
  bindDatasets();
  bindChat();
  bindTokenizer();
  const initial = location.hash.slice(1);
  selectTab(TABS.includes(initial) ? initial : 'training');
  bindTraining();
  bindInspector();
  bindExport();
  bindEvaluation();
  bindEvalSuite();
  bindVisualizations();
  document.addEventListener('keydown', handleEscape);

  try {
    const saved = JSON.parse(store.get('slm-job'));
    if (saved?.job_id) state.job = { ...saved, stopping: false, attached: false };
  } catch { /* 壊れた保存値は無視する */ }

  loadEnv();
  if (currentTab() !== 'guide') refreshRuns();
  if (currentTab() === 'tokenizer') refreshCheckpoints();
  if (state.job) {
    renderJob();
    pollJob();
  }
  // CLI から始めた学習も一覧に現れるようにする。
  setInterval(() => {
    if (!document.hidden && currentTab() === 'training' && state.job?.status !== 'running') refreshRuns();
  }, 8000);
  addEventListener('focus', () => ['guide', 'training'].includes(currentTab()) ? refreshGuide() : refreshModels());
}

/* ================= 可視化 ================= */

let steps = [];
let playback = null;

function pauseBpe() {
  clearInterval(playback);
  playback = null;
  $('#bpe-play').textContent = '自動再生';
}

function resetBpe() {
  pauseBpe();
  steps = [];
  $('#bpe-controls').hidden = true;
  $('#bpe-message').textContent = '上の入力欄に 256 文字以内のテキストを入力してください。';
}

async function loadBpe(text, signal) {
  if (Array.from(text).length > 256) return;
  const message = $('#bpe-message');
  message.textContent = 'マージ規則を確認中';
  try {
    const data = await api('/api/tokenizer/merges', { body: { text }, signal });
    if (signal.aborted) return;
    steps = data.steps;
    message.textContent = steps.length === 1 ? '適用できるマージ規則がありません。'
      : steps.at(-1).truncated ? '最初の 119 回のマージを表示しています。' : '';
    $('#bpe-step').max = steps.length - 1;
    $('#bpe-step').disabled = $('#bpe-play').disabled = steps.length === 1;
    $('#bpe-controls').hidden = false;
    showStep(0);
  } catch (error) {
    if (!signal.aborted) message.replaceChildren(errorNotice(error));
  }
}

function showStep(index) {
  const { pair, merged, tokens, count } = steps[index];
  const end = steps.length - 1;
  const bytes = encoder.encode($('#tok-text').value).length;
  $('#bpe-position').textContent = `${index} / ${end}`;
  $('#bpe-step').value = index;
  $('#bpe-prev').disabled = index === 0;
  $('#bpe-next').disabled = index === end;
  $('#bpe-stats').textContent = `${bytes} バイト → ${count} トークン（${fmtPercent(1 - count / bytes)} 削減）`;
  $('#bpe-pair').replaceChildren(...(pair
    ? [h('mark', null, tokenLabel(pair[0])), ' + ', h('mark', null, tokenLabel(pair[1])), ' → ', tokenLabel(merged)]
    : ['初期状態']));
  $('#bpe-tokens').replaceChildren(...tokens.map((token) =>
    h(token === merged ? 'mark' : 'span', { title: token }, tokenLabel(token))));
  if (index === end) pauseBpe();
}

let attentionRequest = null;
let attentionData = null;

function resetAttention() {
  attentionRequest?.abort();
  $('#attn-map').replaceChildren();
  attentionData = null;
  $('#attn-view').hidden = true;
  $('#attn-result').hidden = true;
  $('#attn-message').replaceChildren();
  $('#attn-run').disabled = false;
}

async function runAttention(event) {
  event.preventDefault();
  resetAttention();
  const [run_id, which] = $('#attn-ckpt').value.split('/');
  const controller = attentionRequest = new AbortController();
  const message = $('#attn-message');
  $('#attn-run').disabled = true;
  message.textContent = 'Attention を計算中';
  try {
    const body = { run_id, which, text: $('#attn-text').value, max_tokens: 32 };
    const data = await api('/api/inspect/attention', { body, signal: controller.signal });
    if (controller.signal.aborted) return;
    store.set('slm-observed', $('#attn-ckpt').value);
    attentionData = data;
    const options = (length, label) => Array.from({ length }, (_, i) =>
      h('option', { value: String(i) }, `${label} ${i + 1}`));
    $('#attn-layer').replaceChildren(...options(data.n_layers, 'レイヤー'));
    $('#attn-head').replaceChildren(...options(data.n_heads, 'ヘッド'));
    drawAttention();
    $('#attn-view').hidden = false;
    $('#attn-result').hidden = false;
    message.textContent = `${data.tokens.length} トークン · ${data.n_layers} 層 · ${data.n_heads} ヘッド`;
  } catch (error) {
    if (!controller.signal.aborted) message.replaceChildren(errorNotice(error));
  } finally {
    if (!controller.signal.aborted) $('#attn-run').disabled = false;
  }
}

function drawAttention() {
  const { tokens, weights } = attentionData;
  const matrix = weights[$('#attn-layer').value][$('#attn-head').value];
  const labels = tokens.map(tokenLabel);
  const size = tokens.length;
  const unit = Math.min(64, 480 / size);
  const edge = unit * size;
  const svg = s('svg', { viewBox: `-82 -82 ${edge + 86} ${edge + 86}`, width: edge + 86,
    role: 'group', 'aria-label': '因果 Attention の重み' });
  let current;
  const cells = matrix.map((row, y) => {
    const chars = Array.from(labels[y]);
    const label = chars.length > 6 ? chars.slice(0, 5).join('') + '…' : labels[y];
    const mid = (y + 0.5) * unit;
    svg.append(s('text', { x: -6, y: mid, 'dominant-baseline': 'middle', 'text-anchor': 'end' }, label),
      s('text', { transform: `translate(${mid},-6) rotate(-90)`, 'dominant-baseline': 'middle' }, label));
    return row.map((value, x) => {
      const title = `${labels[y]} → ${labels[x]}: ${value.toFixed(3)}`;
      const masked = x > y;
      const cell = s('rect', { x: x * unit, y: y * unit, width: unit, height: unit,
        class: masked ? 'masked' : '', fill: masked ? 'var(--sunken)' : 'var(--accent)',
        'fill-opacity': masked ? 1 : 0.24 + 0.76 * value,
        tabindex: -1, role: 'img', 'aria-label': title });
      const show = () => { $('#attn-value').textContent = `[${y + 1}, ${x + 1}] ${title}`; };
      cell.addEventListener('pointerenter', show);
      cell.addEventListener('focus', () => {
        current.tabIndex = -1;
        current = cell;
        cell.tabIndex = 0;
        show();
      });
      cell.addEventListener('click', () => cell.focus());
      cell.addEventListener('keydown', (event) => {
        const next = { ArrowRight: cells[y][x + 1], ArrowLeft: cells[y][x - 1],
          ArrowDown: cells[y + 1]?.[x], ArrowUp: cells[y - 1]?.[x] }[event.key];
        if (!event.key.startsWith('Arrow')) return;
        event.preventDefault();
        next?.focus();
      });
      svg.append(cell);
      return cell;
    });
  });
  current = cells[0][0];
  current.tabIndex = 0;
  $('#attn-value').textContent = '[1, 1] ' + current.getAttribute('aria-label');
  $('#attn-map').replaceChildren(svg);
}

function bindVisualizations() {
  $('#attn-form').addEventListener('submit', runAttention);
  $('#attn-ckpt').addEventListener('change', resetAttention);
  $('#attn-text').addEventListener('input', resetAttention);
  for (const id of ['attn-layer', 'attn-head']) $('#' + id).addEventListener('change', drawAttention);
  const range = $('#bpe-step');
  const move = (offset) => {
    pauseBpe();
    showStep(Number(range.value) + offset);
  };
  range.addEventListener('input', () => move(0));
  $('#bpe-prev').addEventListener('click', () => move(-1));
  $('#bpe-next').addEventListener('click', () => move(1));
  $('#bpe-play').addEventListener('click', () => {
    if (playback) return pauseBpe();
    if (range.value === range.max) showStep(0);
    $('#bpe-play').textContent = '一時停止';
    playback = setInterval(() => showStep(Number(range.value) + 1), 900);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseBpe(); });
}

/* ================= 0から構築 ================= */

const methods = {
  pretrain: {
    name: 'Pretrain', effect: 'テキストの続きを学び、言葉のつながりを覚えます。',
    inputs: 'プリセット、学習済み辞書、前処理済みの学習・検証データ',
  },
  sft: {
    name: 'SFT', effect: 'お手本の返答を学び、指示に沿って答えるよう調整します。',
    inputs: '自作フルモデルと学習時の辞書、会話 JSONL',
    fields: 'messages', example: ['質問の続きを書く', '質問に答える'],
  },
  lora: {
    name: 'LoRA', effect: '本体を固定し、少ない学習パラメータで SFT します。',
    inputs: '自作フルモデルと学習時の辞書、会話 JSONL',
    fields: 'messages', example: ['自由な書式で答える', '指定の書式で答える'],
  },
  dpo: {
    name: 'DPO', effect: '同じ質問への回答を比較して、好ましい方を選びやすくします。',
    inputs: '自作フルモデルと学習時の辞書、同じ構成の参照モデル、良悪ペアの JSONL',
    fields: 'prompt / chosen / rejected', example: ['長く説明する', '要点から答える'],
  },
  grpo: {
    name: 'GRPO', effect: '複数の回答候補を生成し、正解判定の報酬で調整します。',
    inputs: '自作フルモデルと学習時の辞書、同じ構成の参照モデル、正解つき問題の JSONL',
    fields: 'prompt / answer', example: ['8 + 9 に「16」', '8 + 9 に「17」'],
  },
  'hf-sft': {
    name: 'HF SFT', effect: 'ローカルの HF ベースを LoRA で会話タスクに適応させます。',
    inputs: 'HF extra、data/hf-models/ 内のベースモデル、会話 JSONL',
    fields: 'messages', example: ['通常文で返す', '指定された JSON 形式で返す'],
  },
};
const guideMethods = Object.keys(methods).filter((method) => method !== 'pretrain');
const dataKind = (method) => ['lora', 'hf-sft'].includes(method) ? 'sft' : method;
const isPreference = (method) => method === 'dpo' || method === 'grpo';
const ready = (reason) => ({ state: 'ready', label: '実行可', reason });
const caution = (reason, label = '要準備') => ({ state: 'caution', label, reason });
const unsupported = (reason) => ({ state: 'unsupported', label: '対象外', reason });
const unchecked = (reason) => caution(reason, '未確認');
const checking = () => caution('最新の準備状況を取得しています。', '確認中');
const unavailable = (subject) => unchecked(`${subject}を取得できません。準備状況を更新してください。`);
const mergeRequired = (method) => caution(
  `学習時の元モデルと辞書を用意し、先にフルモデルへマージしてください。${method === 'lora' ? 'マージしたモデルに新しい LoRA を学習できます。' : ''}`, '要マージ');
const preferSft = () => caution('実行できます。先に SFT を推奨します。', 'SFT推奨');

function methodDetails({ effect, inputs, fields, example }) {
  return [
    h('p', null, effect),
    h('p', { class: 'method-inputs' }, h('strong', null, '必要な入力　'), inputs,
      ...(fields ? ['（', h('code', null, fields), '）'] : [])),
    example && h('p', { class: 'method-example' }, h('strong', null, '学習で目指す変化　'), example.join(' → ')),
  ];
}

function readinessBadge({ state, label }) {
  const symbol = { ready: 'check', caution: 'alert', unsupported: 'x' };
  return h('span', { class: 'method-badge', 'data-state': state }, icon(symbol[state]), label);
}

function announceReadiness(target, message) {
  if (target.textContent !== message) target.textContent = message;
}

const guideCourseKey = 'slm-guide-course';
const guideCourses = new Map([
  ['ja-nano', { name: '日本語お試し', dataset: 'wiki-ja', docs: 2000, vocab: 8192, preset: 'nano', max: 300, batch: 4 }],
  ['ja-small', { name: '日本語しっかり', dataset: 'wiki-ja', docs: 8000, vocab: 12000, preset: 'small', max: 600, batch: 4 }],
  ['en-nano', { name: '英語 TinyStories お試し', dataset: 'tinystories-en', docs: 5000, vocab: 4096, preset: 'nano', max: 300, batch: 4 }],
]);
const guide = { step: 1, workspace: null, workspaceStatus: 'loading', busy: false, job: null, polling: false, sequence: 0, course: null };
const guideSteps = ['コーパス準備', '辞書（トークナイザー学習）', '事前学習', '初心者キット事後学習', '量子化書き出し＆FP32 比較'];

const kit = { report: null, pending: false, failed: false, revision: 0 };
const courses = [
  ['sft', '1　お手本をまねる', 'Loss と Val loss で学習用と検証用の誤差を比べます。LoRA では学習対象パラメータ数にも注目しましょう。'],
  ['dpo', '2　好ましい回答を選ぶ', 'Margin は良い回答と悪い回答の評価差、Accuracy は良い回答が上回った割合です。'],
  ['grpo', '3　正解を報酬にする', 'Reward と Val reward で正解率を比べます。Zero adv は候補間で報酬に差がなかった割合です。'],
];

const hfGuideSource = 'hf-base';
const selectedGuideModel = (list = state.checkpoints) => list.find((c) =>
  c.which !== 'HF' && ckptKey(c) === $('#guide-source').value);

function updateGuideSources(models) {
  const source = $('#guide-source');
  const previous = source.value;
  const adapters = posttrainModels.adapters.map((run) => h('option', { value: `${run}/adapter` }, `${run} / LoRA`));
  const options = models.map((c) => h('option', { value: ckptKey(c) }, `${c.run_id} / ${c.which} (step ${c.step})`));
  options.push(...adapters);
  if (!options.length) options.push(h('option', { value: '' },
    posttrainModels.customError || posttrainModels.adapterError ? '取得できません' : '選べる自作モデルはありません'));
  options.push(h('option', { value: hfGuideSource }, 'HF ベースモデル（種別案内）'));
  const preferred = models.find((c) => ckptKey(c) === previous)
    ?? models.find((c) => c.run_id === state.runId && c.which === 'latest')
    ?? models.find((c) => c.which === 'latest') ?? models[0];
  if (source.dataset.chosen && !options.some((option) => option.value === previous)) delete source.dataset.chosen;
  const value = source.dataset.chosen ? previous : preferred ? ckptKey(preferred) : options[0].value;
  source.replaceChildren(...options);
  source.value = value;
}

function modelSuitability(method, type) {
  if (type === 'hf') return method === 'hf-sft'
    ? caution('HF extra を有効にし、ローカルモデルを指定してください。')
    : unsupported(method === 'lora' ? 'HF ベースには HF SFT を使います。' : '自作フルモデルを選んでください。');
  if (type === 'loading') return checking();
  if (type === 'error') return unavailable('モデル一覧');
  if (type === 'empty') return caution(method === 'hf-sft' ? 'HF ベースを data/hf-models/ に用意してください。'
    : isPreference(method) ? '工程 3 でフルモデルを保存し、先に SFT を推奨します。'
      : '工程 3 でフルモデルを保存してください。');
  if (method === 'hf-sft') return unsupported('data/hf-models/ の HF ベースを使います。');
  if (type === 'adapter') return mergeRequired(method);
  if (type === 'base' && isPreference(method)) return preferSft();
  return ready({
    sft: type === 'posttrained' ? '会話データで追加調整できます。' : '会話データで全体を調整できます。',
    lora: type === 'posttrained' ? '新しい LoRA を学習できます。' : '本体を固定して追加重みを学習できます。',
    dpo: '良悪ペアで好みを調整できます。',
    grpo: '正解つき問題で報酬学習できます。',
  }[method]);
}

function renderGuideMatrix() {
  const source = $('#guide-source').value;
  const model = selectedGuideModel();
  const type = source === hfGuideSource ? 'hf' : posttrainModels.pending ? 'loading'
    : posttrainModels.customError || posttrainModels.adapterError ? 'error'
      : model ? model.posttrained ? 'posttrained' : 'base' : source.endsWith('/adapter') ? 'adapter' : 'empty';
  const heading = {
    hf: 'HF ベースモデル（種別案内）', loading: 'モデル一覧を確認中',
    error: 'モデル一覧を取得できません。準備状況を更新してください。',
    posttrained: '事後学習済みフルモデル', base: '事前学習済みフルモデル',
    adapter: '未マージ LoRA（自作）', empty: 'モデル未作成',
  }[type];
  const selected = source && source !== hfGuideSource ? ` · ${source}` : '';
  const typeLabel = $('#guide-source-type');
  if (typeLabel.textContent === heading + selected) return;
  typeLabel.textContent = heading + selected;
  const checks = guideMethods.map((method) => [method, modelSuitability(method, type)]);
  $('#guide-matrix').replaceChildren(...checks.map(([method, result]) => h('li', { 'data-compatibility': method },
    h('strong', null, methods[method].name), readinessBadge(result), h('p', { class: 'method-reason' }, result.reason))));
  const summary = ['base', 'posttrained', 'adapter', 'hf', 'empty'].includes(type)
    ? checks.map(([method, result]) => `${methods[method].name} ${result.label}`).join('、') : '';
  announceReadiness($('#guide-matrix-status'), [heading, summary].filter(Boolean).join('。'));
}

function pretrainReadiness() {
  if (guide.workspaceStatus === 'loading') return checking();
  if (guide.workspaceStatus === 'error') return unavailable('前処理の状態');
  const tokenizer = guide.workspace?.tokenizer;
  if (!tokenizer?.ready) return caution('工程 2 で辞書と学習・検証の前処理済みデータを用意してください。');
  const preset = $('input[name="preset"]:checked')?.value ?? 'nano';
  const min = presetConfig(preset).context_len + 1;
  const { train_tokens: train, val_tokens: val } = tokenizer;
  const counts = `学習 ${fmtInt(train)} / 検証 ${fmtInt(val)}。`;
  if (Math.min(train, val) < min) return caution(`${counts}両方に ${fmtInt(min)} トークン以上必要です。`);
  if (!state.env) return unchecked('実行環境を確認してください。CPU でも実行できます。');
  return ready(`${counts}${state.env.device === 'cuda' ? 'CUDA' : 'CPU'} で実行できます。`);
}

function datasetReadiness(method, path) {
  const kind = dataKind(method);
  const item = kit.report?.datasets?.[kind];
  if (!path.endsWith('.jsonl')) return caution('data/ 内の .jsonl ファイルを指定してください。');
  if (path === (item?.path ?? `data/${kind}-kit.jsonl`)) {
    if (kit.pending) return checking();
    if (kit.failed) return unavailable('キット教材の状態');
    if (!item) return checking();
    if (item.state === 'ready') return null;
    const reason = {
      missing: 'キット教材が未作成です。工程 4 の「教材を一括準備」を実行してください。',
      invalid: 'キット教材の内容に問題があります。工程 4 の修復案内を確認してください。',
      unsafe: 'キット教材の保存先に問題があります。工程 4 の保存先案内を確認してください。',
      unreadable: 'キット教材を読み取れません。data/ の権限を確認してください。',
    };
    return caution(reason[item.state] ?? '工程 4 でキット教材の状態を確認してください。');
  }
  if (path === `data/${kind}-demo.jsonl`) {
    if (guide.workspaceStatus === 'error') return unavailable('デモデータの状態');
    const exists = guide.workspace?.demos?.[kind];
    if (exists === undefined) return guide.workspaceStatus === 'loading'
      ? checking() : unchecked('デモデータの準備状況は未確認です。');
    return exists ? null : caution('デモデータが未作成です。工程 4 の解説カードから準備してください。');
  }
  return unchecked('指定した JSONL の実在・形式は未確認です。');
}

function checkpointReadiness(list, run, which, label, method) {
  if (!run) return caution(`${label}の Run を指定してください。`);
  if (posttrainModels.customError) return unavailable('チェックポイント一覧');
  if (list.some((c) => c.run_id === run && c.which === which)) return null;
  if (posttrainModels.pending) return checking();
  if (which === 'best' && list.some((c) => c.run_id === run && c.which === 'latest')) {
    return caution(`${label}の best がありません。latest を選んでください。`);
  }
  if (!list.some((c) => c.run_id === run) && posttrainModels.adapters.includes(run)) return mergeRequired(method);
  if (posttrainModels.adapterError) return unavailable('LoRA アダプター一覧');
  return caution(`${label}に指定の Run／チェックポイントが一覧にありません。`);
}

function jobReadiness(method, list, input) {
  if (method === 'pretrain') return pretrainReadiness();
  const dataset = datasetReadiness(method, input('dataset'));
  const preparation = (result) => result?.label === '要準備' || result?.label === '要マージ';
  if (method === 'hf-sft') {
    const model = input('model');
    const parts = model.split('/').filter((part) => part && part !== '.');
    const hfPath = !model.startsWith('/') && parts[0] === 'data' && parts[1] === 'hf-models' &&
      parts.length > 2 && !parts.includes('..');
    if (model && !hfPath) {
      return unsupported('HF SFT には data/hf-models/ 内の HF ベースモデルを指定してください。');
    }
    if (posttrainModels.hf === false) return caution('HF extra が必要です。uv run --extra hf llm studio で再起動してください。');
    if (!model) return caution('data/hf-models/ 内のベースモデルを指定してください。');
    if (preparation(dataset)) return dataset;
    if (posttrainModels.hf === null) return posttrainModels.pending ? checking() : unavailable('HF extra の状態');
    const hf = unchecked('HF フォルダーの実在、safetensors、チャットテンプレートと EOS は未確認です。');
    return dataset ? unchecked(hf.reason + dataset.reason) : hf;
  }
  const run = input('source');
  const which = input('source_which');
  const source = list.find((c) => c.run_id === run && c.which === which);
  const model = checkpointReadiness(list, run, which, '学習元', method);
  const refRun = input('reference');
  const refWhich = input('reference_which') || (refRun ? 'latest' : which);
  const reference = isPreference(method) ? checkpointReadiness(list, refRun || run, refWhich, '参照先', method) : null;
  if (preparation(model)) return model;
  if (preparation(reference)) return reference;
  const refModel = reference || !isPreference(method) ? null : list.find((c) => c.run_id === (refRun || run) && c.which === refWhich);
  if (!model && source?.config && refModel?.config && Object.entries(source.config).some(([key, value]) =>
    Object.hasOwn(refModel.config, key) && refModel.config[key] !== value)) {
    return caution('学習元と参照先のモデル構成が一致しません。構成が同じチェックポイントを選んでください。');
  }
  if (guide.workspaceStatus === 'loading') return model ?? reference ?? checking();
  if (guide.workspaceStatus === 'error') return model ?? reference ?? unavailable('辞書の準備状況');
  const vocab = guide.workspace?.tokenizer?.vocab_size;
  if (vocab == null) return caution('トークナイザーが未準備です。工程 2 で辞書を用意してください。');
  if (!model && vocab && source?.config?.vocab_size && source.config.vocab_size !== vocab) {
    return caution('学習元と辞書の語彙サイズが一致しません。学習時と同じ辞書を用意してください。');
  }
  if (preparation(dataset)) return dataset;
  return model ?? reference ?? dataset ?? {
    ...unchecked('学習時と同じ辞書が必要です。辞書の指紋一致は未確認です。'),
    recommendSft: isPreference(method) && !source.posttrained,
  };
}

function renderJobMethod() {
  const list = state.checkpoints.filter((c) => c.which !== 'HF');
  const form = $('#job-form');
  const input = (name) => form.elements[name].value.trim();
  const kind = jobKind();
  const method = kind === 'sft' && form.elements.lora.checked ? 'lora' : kind;
  const info = methods[method];
  const result = jobReadiness(method, list, input);
  const subject = kind === 'pretrain' ? '' : [kind === 'hf-sft' ? input('model')
    : input('source') && `${input('source')}/${input('source_which')}`, input('dataset')].filter(Boolean).join(' · ');
  $('#job-method').replaceChildren(...[
    h('div', { class: 'method-heading' }, h('h3', { id: 'job-method-title' }, method === 'lora' ? 'SFT + LoRA' : info.name),
      readinessBadge(result)),
    h('p', { class: 'method-reason' }, result.reason),
    result.recommendSft && h('p', { class: 'method-reason' }, '事前学習済みモデルから実行できます。先に SFT を推奨します。'),
    subject && h('p', { class: 'method-subject' }, subject),
    ...methodDetails(info),
  ].filter(Boolean));
  announceReadiness($('#job-method-status'), `${info.name}、${result.label}。${result.reason}`);
}

function kitModels() {
  const runs = new Map();
  for (const c of state.checkpoints) {
    if (c.which === 'latest' || (c.which === 'best' && !runs.has(c.run_id))) runs.set(c.run_id, c);
  }
  const sorted = [...runs.values()].sort((a, b) => (b.mtime_ms ?? 0) - (a.mtime_ms ?? 0));
  const base = sorted.filter((c) => !c.posttrained);
  const post = sorted.filter((c) => c.posttrained);
  const fallback = base.find((c) => c.run_id === 'pretrain') ?? base.find((c) => c.run_id === state.runId) ?? base[0];
  const guideSource = $('#guide-source');
  const selected = guideSource.dataset.chosen
    ? selectedGuideModel()
    : undefined;
  const sft = selected ?? fallback;
  return {
    sft, lora: sft,
    dpo: post.find((c) => /^kit-sft(-\d+)?$/.test(c.run_id)),
    grpo: post.find((c) => /^kit-dpo(-\d+)?$/.test(c.run_id)),
    before: selected && !selected.posttrained ? selected : fallback,
    after: post.find((c) => /^kit-(sft|dpo|grpo)(-\d+)?$/.test(c.run_id)) ?? post[0],
  };
}

function syncKit(busy) {
  const models = kitModels();
  const needs = {
    sft: '工程 3 で事前学習を完了してください。',
    dpo: 'SFT を完了するか、LoRA を kit-sft 系の Run にマージしてください。',
    grpo: 'DPO を完了して kit-dpo 系の Run を保存してください。',
  };
  $('#kit-prepare').disabled = busy;
  $('#kit-prepare').setAttribute('aria-busy', String(kit.pending));
  for (const [kind] of courses) {
    const source = models[kind];
    $('#kit-source-' + kind).textContent = source ? `学習元${kind === 'sft' ? '' : '・固定参照'}　${ckptKey(source)}` : needs[kind];
  }
  for (const button of $$('[data-course]')) {
    button.disabled = busy || !models[button.dataset.course];
  }
  $('#kit-merge').hidden = !kitAdapter();
  $('#kit-merge').disabled = busy;
  const { before, after } = models;
  $('#kit-pair').textContent = !before ? needs.sft : !after ? 'SFT を完了するか、LoRA をマージしてください。'
    : `${ckptKey(before)} → ${ckptKey(after)}　質問を選び、対話画面で送信してください。`;
  for (const button of $$('#kit-questions button')) button.disabled = busy || !!state.gen || !before || !after;
}

function kitAdapter() {
  return [...$('#adapter-run').options].map((option) => option.value)
    .filter((id) => /^kit-lora(-\d+)?$/.test(id)).sort((a, b) => a.localeCompare(b, 'en', { numeric: true })).at(-1);
}

function renderKit(report, error) {
  kit.report = report;
  const labels = { missing: '未作成', ready: '準備済み', invalid: '内容に問題あり', unsafe: '危険なパス', unreadable: '読み取り不可' };
  const items = Object.entries(report?.datasets ?? {});
  const data = $('#kit-data');
  const open = new Set($$('#kit-data details[open]').map((item) => item.id));
  data.replaceChildren(...items.map(([kind, item]) => {
    const title = [h('strong', null, kind.toUpperCase()), `　${item.count ?? '?'} / ${item.expected_count} 件　${labels[item.state]}　`,
      h('code', null, item.path), item.error?.line ? `（${item.error.line} 行目）` : ''];
    if (item.state !== 'ready') return h('p', null, title);
    const id = 'kit-preview-' + kind;
    return h('details', { id, open: open.has(id) }, h('summary', null, ...title, '　先頭 2 件'),
      item.samples.map((row) => h('p', null, kind === 'sft'
        ? `質問　${row.messages[0].content}\n回答　${row.messages[1].content}`
        : kind === 'dpo' ? `質問　${row.prompt}\n良い例　${row.chosen}\n悪い例　${row.rejected}`
          : `問題　${row.prompt}\n正解　${row.answer}`)));
  }));
  $('#kit-status').textContent = report?.ready ? '3 種類の教材を準備済みです。' : report ? '教材の状態をご確認ください。' : '状態を取得できません。';
  const box = $('#kit-error');
  box.replaceChildren();
  if (error?.status === 409 && error.message === 'GPU busy') box.append(errorNotice(error));
  else if (items.some(([, d]) => d.state === 'unsafe') || error?.status === 422) {
    box.append(notice({ title: '保存先を確認してください', text: 'data/ と教材ファイルのリンクや種類を確認し、再試行してください。' }));
  } else if (items.some(([, d]) => d.state === 'invalid') || error?.status === 409) {
    box.append(notice({ title: '教材を修復してください', text: '次のコマンドは教材 3 種類を上書きします。編集内容を退避してから実行し、準備状況を更新してください。',
      commands: ['uv run llm kit prepare --force'] }));
  } else if (items.some(([, d]) => d.state === 'unreadable')) {
    box.append(notice({ title: 'data/ の読み取り権限を確認してください。' }));
  } else if (error && !report?.ready) {
    box.append(errorNotice(error));
    box.append(h('p', null, '接続と保存先を確認し、「教材を一括準備」で再試行してください。'));
  }
}

async function loadKit(prepare = false) {
  if (kit.pending) return;
  const revision = ++kit.revision;
  kit.pending = prepare;
  $('#kit-data').setAttribute('aria-busy', 'true');
  $('#kit-status').textContent = prepare ? '教材を準備中です…' : '教材を確認中です…';
  $('#kit-error').replaceChildren();
  syncGuideControls();
  try {
    const report = prepare ? await api('/api/kit/prepare', { body: {} }) : await api('/api/kit/status');
    if (revision === kit.revision) {
      kit.failed = false;
      renderKit(report);
    }
    return report.ready;
  } catch (error) {
    const report = prepare ? await api('/api/kit/status').catch(() => null) : kit.report;
    if (revision === kit.revision) {
      kit.failed = !prepare || !report;
      renderKit(report, error);
    }
    return false;
  } finally {
    if (revision === kit.revision) {
      kit.pending = false;
      $('#kit-data').setAttribute('aria-busy', 'false');
      syncGuideControls();
      renderJobMethod();
    }
  }
}

async function configureCourse(method) {
  const kind = method === 'lora' ? 'sft' : method;
  if (kit.report?.datasets?.[kind]?.state !== 'ready' && !await loadKit(true)) {
    $('#kit-prepare').focus();
    return;
  }
  const source = kitModels()[method];
  if (!source || currentTab() !== 'guide' || guide.step !== 4) return;
  configurePosttraining(method, ckptKey(source), {
    dataset: kit.report.datasets[kind].path,
    run_id: nextRunId('kit-' + method),
    batch_size: kind === 'grpo' ? 1 : 2,
    ...(kind !== 'sft' && { reference: source.run_id, reference_which: source.which }),
    ...(kind === 'grpo' && { max_steps: 30, max_new_tokens: 12 }),
  });
}

function bindKit() {
  $('#kit-prepare').addEventListener('click', () => loadKit(true));
  $('#guide-source').addEventListener('change', (event) => {
    event.target.dataset.chosen = '1';
    syncGuideControls();
  });
  const action = (method, label) => h('button', { class: 'btn', 'data-course': method, onclick: () => configureCourse(method) }, label);
  const merge = h('button', { class: 'btn', id: 'kit-merge', onclick: () => openMerge(kitAdapter(), 'kit-sft') },
    'LoRA をマージする');
  for (const [kind, title, text] of courses) {
    $('#kit-course').append(h('div', { class: 'kit-step' },
      h('div', null, h('strong', null, title), h('p', null, text), h('small', { id: 'kit-source-' + kind })),
      h('div', { class: 'kit-actions' }, action(kind, kind.toUpperCase() + ' を設定'),
        kind === 'sft' && action('lora', 'LoRA を設定'), kind === 'dpo' && merge)));
  }
  for (const question of ['お昼ですね、こんにちは。', '地球は何の周りを回る？', '虹とは？ 短く説明して。', '8＋9は？', '等差数列 3, 5, 7, ? 答えは数字だけ。']) {
    $('#kit-questions').append(h('button', { class: 'btn', onclick: () => openGuideTool('compare', question) }, question));
  }
}

function openMerge(run, target) {
  clearClone();
  $('#job-form').elements.kind.value = 'sft';
  syncJobKind();
  selectTab('training', true);
  $('#adapter-run').value = run;
  $('#merge-id').value = nextRunId(target);
  $('#merge-id').focus();
}

function showGuideStep(step) {
  guide.step = step;
  for (const [i, button] of $$('#guide-steps button').entries()) {
    const active = i + 1 === step;
    if (active) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
    $(`#guide-${i + 1}`).hidden = !active;
  }
  syncGuideControls();
}

function guideBusyReason() {
  if (guide.busy) return 'ガイドの処理が終わるまでコースを適用できません。';
  if (kit.pending) return '初心者キットの準備が終わるまでコースを適用できません。';
  if (state.job?.status === 'running') return '学習が終わるまでコースを適用できません。';
  return '';
}

function guideRunListReason() {
  if (runsStatus === 'loading' || posttrainModels.pending) return 'Run・モデル一覧を確認中です。';
  if (runsStatus === 'error' || posttrainModels.customError || posttrainModels.adapterError || posttrainModels.hfError) {
    return 'Run・モデル一覧を取得できません。「準備状況を更新」で再試行してください。';
  }
  return '';
}

function syncGuideCourseControls(reason = guideBusyReason()) {
  const blocked = reason || guideRunListReason();
  for (const button of $$('#guide-course-buttons button')) button.disabled = Boolean(blocked);
  announceReadiness($('#guide-course-lock'), blocked);
}

function renderGuideEstimate() {
  const el = $('#guide-course-estimate');
  const course = guide.course;
  el.hidden = !course;
  if (!course) return;
  const device = String(state.env?.device ?? '').trim().toLowerCase().replace(/:\d+$/, '');
  const nowrap = (text) => h('span', { class: 'nowrap' }, text);
  const environment = {
    cuda: ['CUDA', '数分〜数十分', ['VRAM ', Number.isFinite(state.env?.vram) && state.env.vram > 0
      ? nowrap(fmtBytes(state.env.vram)) : '未取得']],
    mps: ['MPS', '数十分以上', '共有メモリ（搭載容量は未取得）'],
    cpu: ['CPU', '数十分〜数時間以上', 'RAM（搭載容量は未取得）'],
  };
  const [label, time, capacity] = Object.hasOwn(environment, device) ? environment[device]
    : ['実行環境未確認', '未取得', '搭載容量は未取得'];
  const { trainBytes } = breakdown({ ...presetConfig(course.preset), vocab_size: course.vocab });
  el.replaceChildren(
    h('strong', null, '事前学習の目安（コース既定値）'),
    h('p', null, nowrap(course.dataset), ' ', nowrap(`${fmtInt(course.docs)} 件`),
      ` / 語彙 ${fmtInt(course.vocab)} / ${course.preset} / `, nowrap(`${fmtInt(course.max)} step`),
      ' / ', nowrap(`batch ${course.batch}`)),
    h('p', null, `${label} / 所要時間 ${time} / `, capacity,
      time !== '未取得' && course.preset === 'small' ? ['。small / ', nowrap('600 step'), ' は長い側が目安です。'] : ''),
    h('p', null, '学習用メモリの概算 ', nowrap(fmtBytes(trainBytes)),
      '（重み・勾配・Adam）。活性化や実行時領域が別途必要です。'),
    h('p', { class: 'hint' }, '機種によって変わる未計測の目安です。ダウンロード、前処理、初回コンパイルの時間は含みません。'),
  );
}

function applyGuideCourse(id, course) {
  if (guideBusyReason() || guideRunListReason()) return;
  const run = nextRunId(id);
  for (const name of ['dataset', 'docs', 'vocab', 'preset', 'max', 'batch']) {
    $(`#guide-${name}`).value = course[name];
  }
  $('#guide-run').value = run;
  $('#guide-run').dataset.dirty = '1';
  $('#guide-dataset').dispatchEvent(new Event('change'));
  guide.course = course;
  guide.chosen = true;
  $('#guide-message').replaceChildren();
  store.set(guideCourseKey, id);
  for (const button of $$('#guide-course-buttons button')) {
    button.setAttribute('aria-pressed', String(button.dataset.guideCourse === id));
  }
  const status = $('#guide-course-status');
  const message = `${course.name}を適用しました。Run ID は `;
  if (status.textContent !== `${message}${run} です。`) {
    status.replaceChildren(message, h('span', { class: 'nowrap' }, run), ' です。');
  }
  renderGuideEstimate();
  showGuideStep(1);
}

function syncGuideControls() {
  const reason = guideBusyReason();
  const busy = Boolean(reason);
  syncGuideCourseControls(reason);
  syncKit(busy);
  renderGuideMatrix();
  const data = guide.workspace;
  const length = presetConfig($('#guide-preset').value).context_len;
  const tooShort = Math.min(data?.tokenizer.train_tokens, data?.tokenizer.val_tokens) <= length;
  const needs = [
    '',
    data?.corpus.ready ? '' : '工程 1 でデモ以外のコーパスを準備してください。',
    !data?.tokenizer.ready ? '工程 2 でトークナイザーを学習してください。'
      : tooShort ? `学習・検証の両方に ${fmtInt(length + 1)} トークン以上必要です。工程 1 で件数を増やし、工程 2 をやり直してください。` : '',
  ];
  $('#guide-requirement').textContent = state.job?.status === 'running'
    ? `${state.job.run_id} を実行中です。終了後に次の処理を開始できます。` : needs[guide.step - 1] || '';
  $('#guide-data button').disabled = busy;
  $('#guide-tokenizer button').disabled = busy || Boolean(needs[1]);
  $('#guide-pretrain button').disabled = busy || Boolean(needs[2]);
  for (const button of $$('[data-method]', $('#guide-4'))) {
    button.disabled = button.dataset.method !== 'hf-sft' &&
      (busy || posttrainModels.customError || !selectedGuideModel());
  }
  const adapter = $('#guide-source').value.endsWith('/adapter');
  $('#guide-merge').hidden = !adapter;
  $('#guide-merge').disabled = busy || posttrainModels.adapterError;
}

function nextRunId(baseId) {
  const used = new Set([...state.runs, ...summaries.map((r) => r.run_id), ...state.checkpoints.map((c) => c.run_id),
    ...posttrainModels.adapters, ...posttrainModels.hfAdapters]);
  let id = baseId;
  for (let n = 2; used.has(id); n++) {
    const suffix = `-${n}`;
    id = baseId.slice(0, 80 - suffix.length) + suffix;
  }
  return id;
}

async function refreshGuide() {
  loadKit();
  if (currentTab() === 'guide') refreshRuns();
  const sequence = ++guide.sequence;
  const summary = $('#guide-summary');
  try {
    const [data] = await Promise.all([api('/api/workspace/status'), refreshModels()]);
    if (sequence !== guide.sequence) return;
    const { corpus, tokenizer, checkpoints_count, lora_count, hf_count } = data;
    const models = state.checkpoints.filter((c) => c.which !== 'HF');
    const done = [corpus.ready, tokenizer.ready, checkpoints_count > 0,
      models.some((c) => c.posttrained) || lora_count > 0 || hf_count > 0,
      exportStatus === 'ready' && exportsList.length > 0 &&
        state.checkpoints.some((c) => ckptKey(c) === store.get('slm-observed'))];
    const next = done.indexOf(false);
    $$('#guide-steps small').forEach((label, i) => {
      label.textContent = done[i] ? '完了' : i === next ? '次のステップ' : '未着手';
    });
    summary.textContent = [
      corpus.ready ? `${fmtInt(corpus.docs)} 件（${fmtBytes(corpus.bytes)}）` : 'コーパス未準備',
      tokenizer.ready ? `語彙 ${fmtInt(tokenizer.vocab_size)} · 学習 ${fmtInt(tokenizer.train_tokens)} / 検証 ${fmtInt(tokenizer.val_tokens)} トークン` : '辞書未準備',
      `チェックポイント ${checkpoints_count} 件`,
    ].join(' · ');
    $('#guide-1 [data-step]').hidden = !corpus.ready;
    for (const button of $$('#guide-2 .btn:not(.btn-primary)')) button.hidden = !tokenizer.ready;
    $('#guide-3 [data-step]').hidden = !models.length;
    if (!$('#guide-run').dataset.dirty) $('#guide-run').value = nextRunId('pretrain');
    guide.workspace = data;
    guide.workspaceStatus = 'ready';
    if (currentTab() === 'guide' && !guide.initialized) {
      guide.initialized = true;
      if (!guide.chosen) showGuideStep(next < 0 ? 5 : next + 1);
    }
    syncGuideControls();
  } catch (error) {
    if (sequence !== guide.sequence) return;
    guide.workspaceStatus = 'error';
    summary.textContent = `準備状況を更新してください（${error.message}）`;
  }
  renderJobMethod();
}

function configurePosttraining(method, source = '', settings = {}) {
  const form = $('#job-form');
  form.reset();
  for (const input of $$('[data-dirty]', form)) delete input.dataset.dirty;
  form.elements.kind.value = method === 'lora' ? 'sft' : method;
  form.elements.lora.checked = method === 'lora';
  syncJobKind(false);
  const [run, which] = source.split('/');
  const values = { ...(source && { source: run, source_which: which }), run_id: nextRunId(method), ...settings };
  for (const [name, value] of Object.entries(values)) {
    form.elements[name].value = value;
    form.elements[name].dataset.dirty = '1';
  }
  selectTab('training', true);
  renderJobMethod();
  $(method === 'hf-sft' ? '#f-model' : '#f-source').focus();
  form.scrollIntoView({ block: 'start' });
}

async function guideJob(kind, read, method) {
  if (guideBusyReason()) return;
  const source = $('#guide-source').value;
  const message = $('#guide-message');
  const body = kind === 'pretrain' ? null : read();
  const label = { data: body?.name, tokenizer: 'トークナイザー学習', pretrain: '事前学習' }[kind];
  guide.busy = true;
  syncGuideControls();
  try {
    if (kind === 'pretrain') {
      message.textContent = '事前学習の Run ID を確認中です。';
      await Promise.all([refreshRuns(), refreshCheckpoints()]);
      if (guideRunListReason()) {
        message.textContent = guideRunListReason();
        return;
      }
      if (state.job?.status === 'running' || kit.pending) {
        message.textContent = '実行中の処理が終わってから事前学習を開始してください。';
        return;
      }
      if (!$('#guide-pretrain').reportValidity()) {
        message.textContent = '事前学習の入力を確認してください。';
        return;
      }
      const training = read();
      const available = nextRunId(training.run_id);
      if (available !== training.run_id) {
        message.replaceChildren(h('p', null, h('code', null, training.run_id), ' は使用済みです。Run ID に ',
          h('code', null, available), ' など別の名前を入力してください。'));
        return;
      }
      message.textContent = `${label} を実行中`;
      await startTraining(kind, training);
      message.textContent = '';
      if (state.job?.status !== 'running') await refreshGuide();
      return;
    }
    message.textContent = `${label} を実行中`;
    const job = await api(`/api/jobs/${kind}`, { body });
    guide.job = { id: job.job_id, result: job, kind, label, method, source };
  } catch (error) {
    message.replaceChildren(errorNotice(error));
  } finally {
    if (!guide.job) {
      guide.busy = false;
      syncGuideControls();
    }
  }
  if (guide.job) await pollGuideJob();
}

async function pollGuideJob() {
  if (!guide.job || guide.polling) return;
  const { id, kind, label, method, source } = guide.job;
  const message = $('#guide-message');
  guide.polling = true;
  message.textContent = `${label} を実行中`;
  const terminal = ['completed', 'failed', 'stopped'];
  let result = guide.job.result;
  let failures = 0;
  try {
    while (!terminal.includes(result.status)) {
      await new Promise((resolve) => setTimeout(resolve, 800));
      try {
        const update = await api(`/api/jobs/${encodeURIComponent(id)}`);
        if (update?.status !== 'running' && !terminal.includes(update?.status)) {
          throw new Error('ジョブの状態が応答にありません');
        }
        result = update;
        failures = 0;
      } catch (error) {
        if (++failures < 3) continue;
        message.replaceChildren(notice({
          title: 'ジョブの状態を確認できません',
          text: `${error.message}。「準備状況を更新」で同じジョブの状態を再確認してください。`,
        }));
        return;
      }
    }
    if (result.status !== 'completed') {
      message.replaceChildren(errorNotice(new Error(result.error || '処理を完了できませんでした')));
      return;
    }
    if (kind === 'tokenizer') {
      tokenizerNeedsInspect = true;
      if (currentTab() === 'tokenizer') inspect();
    }
    message.textContent = `${label} が完了しました。`;
    await refreshGuide();
    if (method && currentTab() === 'guide' && guide.step === 4) configurePosttraining(method, source);
  } finally {
    guide.polling = false;
    if (terminal.includes(result.status)) {
      guide.job = null;
      guide.busy = false;
      syncGuideControls();
    }
  }
}

function openGuideTool(tool, question) {
  if (tool === 'export') {
    selectTab('inspector', false, { keepCheckpoints: true });
    const source = $('#export-ckpt');
    const ready = !posttrainModels.pending && !posttrainModels.customError && source.value && !source.matches(':disabled');
    $(ready ? '#export-form' : '#export-panel').scrollIntoView({ block: 'start', behavior: 'instant' });
    (ready ? source : $('#export-refresh')).focus({ preventScroll: true });
    return;
  }
  selectTab(tool === 'compare' ? 'chat' : tool, true);
  if (tool === 'inspector') {
    $('#attention').scrollIntoView();
    if (!$('#attn-ckpt').disabled) $('#attn-ckpt').focus();
  } else if (tool === 'tokenizer') {
    $('#tok-text').focus();
  } else if (currentTab() === 'chat' && !state.gen) {
    const { before, after } = kitModels();
    if (question) {
      $('input[name="mode"][value="chat"]').checked = true;
      $('#prompt').value = question;
      $('#prompt').focus();
    }
    if (tool === 'compare' && before && after) {
      $('#ckpt-select').dataset.chosen = $('#ckpt-select').value = ckptKey(before);
      $('#compare-ckpt').dataset.chosen = $('#compare-ckpt').value = ckptKey(after);
    }
    $('#compare-mode').checked = tool === 'compare';
    $('#compare-mode').dispatchEvent(new Event('change'));
  }
}

/* ================= データセットの取り込み ================= */

const inspectionLabels = {
  target_tokens: '予測位置', masked_tokens: '教師対象外', supervised_tokens: '教師対象',
  truncated_tokens: '切り詰め', truncated_supervised_tokens: '切り詰めた教師対象',
  prompt_tokens: 'プロンプト', chosen_tokens: '採用回答', rejected_tokens: '不採用回答',
  chosen_minus_rejected: '長さの差（採用 − 不採用）', answer_tokens: '正解', document_tokens: '文書',
  integer: '整数', decimal: '小数', single_line: 'その他の単行', multi_line: '複数行',
  normalization_changed: '正規化で表記が変化',
  sft_truncated: '末尾を切り詰め', sft_zero_supervised: '教師対象が残らない行（学習から除外）',
  dpo_context_exceeded: '回答がコンテキスト長を超過', dpo_identical_tokenized: '両回答のトークン列が同一',
  grpo_context_exceeded: 'プロンプトと生成分がコンテキスト長を超過',
  pretrain_long_document: '学習窓より長い文書',
};

function inspectionList(values) {
  const list = h('dl', { class: 'inspection-list' });
  for (const [key, value] of Object.entries(values)) {
    const display = typeof value === 'number' ? fmtInt(value)
      : `最小 ${value.min} · 最大 ${value.max} · 平均 ${Number(value.mean.toFixed(2))} · P95 ${value.p95}`;
    list.append(h('dt', null, inspectionLabels[key] ?? key), h('dd', null, display));
  }
  return list;
}

function renderInspection(panel, result, hf) {
  const info = result.inspection;
  panel.replaceChildren();
  if (!info) return;
  panel.append(h('h3', null, 'トークン検査'));
  if (hf) panel.append(h('p', null, 'HF SFT のモデルとは異なる Studio のトークナイザーで検査します。'));
  panel.append(h('p', null, 'コンテキスト長 ' + fmtInt(info.context_len),
    info.max_new_tokens == null ? '' : ' · 最大生成トークン ' + fmtInt(info.max_new_tokens)));
  if (info.status === 'unavailable') {
    const message = info.reason === 'tokenizer_missing' ? '工程 2 でトークナイザーを作成してから再検証してください。'
      : '工程 2 でトークナイザーを作り直してから再検証してください。';
    panel.append(h('p', null, '検査できません。' + message));
    return;
  }
  panel.append(h('p', null, `全 ${fmtInt(result.rows)} 件中 ${fmtInt(info.inspected_rows)} 件を検査`,
    info.status === 'partial' ? '。処理上限を超えた行は集計に含みません。' : ''));
  for (const { code, count, lines } of info.warnings) {
    panel.append(h('p', { class: 'inspection-warning' }, inspectionLabels[code] ?? code,
      ` · ${fmtInt(count)} 件（行番号 ${lines.join('、')}${count > lines.length ? ' ほか' : ''}）`));
  }
  if (info.inspected_rows) {
    panel.append(h('h4', null, 'トークン数'), inspectionList(info.stats));
    if (result.kind === 'pretrain') panel.append(h('p', null, '文書の分割・連結前の長さを使った目安です。'));
    if (info.answer_formats) panel.append(h('h4', null, '正解の形式（件数）'), inspectionList(info.answer_formats));
  }
}

function appendInspection(card, detail) {
  if (!detail) return;
  for (const code of detail.warnings) card.append(h('p', { class: 'inspection-warning' }, inspectionLabels[code] ?? code));
  card.append(inspectionList(detail.metrics));
  if (detail.answer_format) card.append(h('p', null, '正解の形式　', inspectionLabels[detail.answer_format]));
  if (!detail.mask) return;
  let end = 0;
  const gap = start => {
    if (start > end) card.append(h('p', null, fmtInt(start - end) + ' トークン省略'));
  };
  for (const span of detail.mask) {
    gap(span.start);
    const [label, style] = span.state === 'supervised' ? ['教師対象', 'mask-supervised']
      : span.state === 'truncated' ? ['切り詰め', 'mask-truncated'] : ['教師対象外', 'mask-masked'];
    card.append(h('div', { class: 'inspection-mask ' + style },
      h('b', null, label, ` [${span.start}, ${span.end})`),
      span.pieces.map(piece => {
        const text = piece === '<|eos|>' ? 'EOS' : tokenLabel(piece);
        const chars = [...text];
        return h('span', null, chars.length > 32 ? chars.slice(0, 32).join('') + '…' : text);
      })));
    end = span.end;
  }
  gap(detail.metrics.target_tokens);
}

function datasetPreview(kind, { line, sample, truncated }, excerpt) {
  const card = h('div', { class: 'dataset-card' },
    h('strong', null, line + ' 行目' + (truncated ? '（抜粋）' : '')));
  let fields = excerpt;
  if (!fields) {
    try {
      const row = JSON.parse(sample);
      const keys = { pretrain: ['text'], dpo: ['prompt', 'chosen', 'rejected'], grpo: ['prompt', 'answer'] };
      fields = kind === 'sft'
        ? row.messages.map(({ role, content }) => [role, content])
        : keys[kind].map(key => [key, row[key]]);
    } catch {
      // Older servers may only provide a truncated, unparseable prefix.
      card.append(h('code', null, sample));
      return card;
    }
  }
  for (const [label, text] of fields) {
    card.append(h('div', { class: 'dataset-entry' },
      h('span', { class: 'dataset-badge' }, label), h('p', null, text)));
  }
  return card;
}

function bindDatasets() {
  const dialog = $('#dataset-dialog');
  const inputs = $('#dataset-inputs');
  const kind = $('#dataset-kind');
  const format = $('#dataset-format');
  const file = $('#dataset-file');
  const content = $('#dataset-content');
  const name = $('#dataset-name');
  const status = $('#dataset-status');
  const error = $('#dataset-error');
  const preview = $('#dataset-preview');
  const inspection = $('#dataset-inspection');
  const context = $('#dataset-context');
  const generation = $('#dataset-generation');
  let previousKind = kind.value;
  let hf = false;
  const validate = $('#dataset-validate');
  const save = $('#dataset-save');
  const overwrite = $('#dataset-overwrite');
  const use = $('#dataset-use');
  const close = $('#dataset-close');
  const options = $('#dataset-options');
  const hints = {
    txt: '文章全体を 1 件として保存します。',
    pretrain: '各行に text を含む JSON を入力してください。',
    sft: '各行の messages 配列に role と content を指定し、assistant の回答を含めます。',
    dpo: '各行に prompt と異なる回答 chosen・rejected を指定します。最低 2 件必要です。',
    grpo: '各行に prompt と正解 answer を文字列で指定します。最低 2 件必要です。',
  };
  let validated = null;
  let saved = null;
  let sequence = 0;
  let hasCorpus = false;
  const corpus = () => kind.value === 'pretrain' && (!name.value || name.value === 'corpus');

  function syncSave() {
    const confirm = Boolean(validated && corpus() && hasCorpus);
    $('#dataset-confirm').hidden = !confirm;
    validate.disabled = inputs.disabled;
    save.disabled = inputs.disabled || !validated || (confirm && !overwrite.checked);
  }

  async function refreshList() {
    const id = ++sequence;
    const list = $('#dataset-list');
    list.replaceChildren(h('li', null, '読み込み中…'));
    try {
      const { datasets } = await api('/api/datasets');
      if (sequence !== id) return;
      hasCorpus = datasets.some(item => item.name === 'corpus');
      syncSave();
      options.replaceChildren(...datasets.map(item => h('option', { value: item.path })));
      list.replaceChildren(...datasets.map(item =>
        h('li', null, item.path, ' · ', fmtBytes(item.bytes), item.builtin ? ' · 組み込み' : '')));
      if (!datasets.length) list.append(h('li', null, '保存済みデータはありません。'));
    } catch (err) {
      if (sequence === id) list.replaceChildren(h('li', null, '一覧を取得できません。', err.message));
    }
  }

  function invalidate() {
    const changed = Boolean(validated || saved);
    validated = saved = null;
    use.hidden = true;
    save.hidden = false;
    overwrite.checked = false;
    preview.replaceChildren();
    inspection.replaceChildren();
    if (kind.value !== previousKind) {
      context.value = '';
      previousKind = kind.value;
    }
    $('#dataset-generation-field').hidden = kind.value !== 'grpo';
    if (kind.value !== 'grpo') generation.value = '';
    error.textContent = '';
    if (changed) status.textContent = '入力が変わりました。再検証してください。';
    else if (!status.textContent) status.textContent = '保存前に形式を検証してください。';
    for (const field of $$('[aria-invalid]', inputs)) field.removeAttribute('aria-invalid');
    format.disabled = kind.value !== 'pretrain';
    $('#dataset-fixed').hidden = !format.disabled;
    if (format.disabled) format.value = 'jsonl';
    file.accept = '.' + format.value;
    name.placeholder = kind.value === 'pretrain' ? '省略時は corpus' : '例: my-data';
    $('#dataset-help').textContent = hints[format.value === 'txt' ? 'txt' : kind.value];
    const selected = file.files[0];
    $('#dataset-filename').textContent = selected?.name ?? '';
    $('#dataset-clear').hidden = !selected;
    $('#dataset-paste').hidden = Boolean(selected);
    syncSave();
  }

  async function readInput() {
    const body = { kind: kind.value, format: format.value };
    const selected = file.files[0];
    if (!selected) return { ...body, content: content.value };
    if (selected.size > 8 * 1024 ** 2) throw new Error('ファイルは 8 MiB までです。');
    const reader = new FileReader();
    body.content_b64 = await new Promise((resolve, reject) => {
      reader.onload = () => resolve(reader.result.split(',')[1]);
      reader.onerror = () => reject(new Error('ファイルを読み込めません。'));
      reader.readAsDataURL(selected);
    });
    return body;
  }

  async function submit(saving) {
    if (inputs.disabled || (saving && save.disabled)) return;
    if (!saving) invalidate();
    inputs.disabled = close.disabled = overwrite.disabled = true;
    syncSave();
    error.textContent = '';
    status.textContent = saving ? '保存中…' : '検証中…';
    try {
      if (!saving) {
        const body = await readInput();
        const request = { ...body };
        for (const [key, field] of [['context_len', context], ['max_new_tokens', generation]]) {
          if (field.validity?.badInput) {
            const message = '検査設定には整数を入力してください。';
            throw new ApiError(422, message, { [key]: message });
          }
          if (field.value) request[key] = Number(field.value);
        }
        const result = await api('/api/datasets/validate', { body: request });
        validated = body;
        status.replaceChildren(h('span', { class: 'dataset-success' }, '✓ 検証済み'),
          ' · ' + fmtInt(result.rows) + ' 件 · 保存時 ' + fmtBytes(result.bytes));
        renderInspection(inspection, result, hf && body.kind === 'sft');
        preview.replaceChildren(...result.preview.map(item => {
          const card = datasetPreview(body.kind, item, result.excerpts?.[item.line]);
          const detail = result.inspection?.preview.find(row => row.line === item.line);
          if (!detail && result.inspection?.status === 'partial') card.append(h('p', null, '処理上限のため未検査'));
          else appendInspection(card, detail);
          return card;
        }));
      } else {
        const body = { ...validated, name: name.value || (corpus() ? 'corpus' : ''), overwrite: corpus() && overwrite.checked };
        saved = await api('/api/datasets/import', { body });
        if (![...options.options].some(option => option.value === saved.path)) {
          options.append(h('option', { value: saved.path }));
        }
        validated = null;
        save.hidden = true;
        preview.replaceChildren();
        inspection.replaceChildren();
        status.textContent = saved.path + (saved.replaced ? ' を置き換えました。' : ' を保存しました。');
        if (saved.kind === 'pretrain') {
          status.textContent += corpus() ? '工程 2 でトークナイザーを再学習してください。'
            : '工程 2 は data/corpus.jsonl を使います。このデータを使うには保存名を corpus にして再検証してください。';
          use.hidden = !corpus();
          use.textContent = '工程 2 へ進む';
          refreshGuide();
        } else {
          use.hidden = false;
          use.textContent = '学習フォームで使う';
          status.textContent += '学習フォームで使うと、入力中の設定は初期化されます。';
        }
        refreshList();
      }
      status.focus();
    } catch (err) {
      status.textContent = '';
      error.textContent = err.message;
      if (err.fields?.context_len) context.setAttribute('aria-invalid', 'true');
      else if (err.fields?.max_new_tokens) generation.setAttribute('aria-invalid', 'true');
      else if (err.fields?.name) name.setAttribute('aria-invalid', 'true');
      else if (!saving && !file.files.length) content.setAttribute('aria-invalid', 'true');
      if (saving && corpus() && err.status === 409 && err.fields?.name) hasCorpus = true;
      error.focus();
    } finally {
      inputs.disabled = close.disabled = overwrite.disabled = false;
      syncSave();
    }
  }

  $('#f-dataset').addEventListener('focus', refreshList, { once: true });
  for (const trigger of $$('.dataset-open')) trigger.onclick = () => {
    const fromGuide = trigger.closest('#guide-1');
    const current = fromGuide ? 'pretrain' : jobKind();
    hf = current === 'hf-sft';
    const preset = fromGuide ? $('#guide-preset').value : $('input[name="preset"]:checked')?.value;
    const checkpoint = state.checkpoints.find(item => item.run_id === $('#f-source').value.trim()
      && item.which === $('#f-source_which').value);
    context.value = (current === 'pretrain' ? presetConfig(preset)?.context_len
      : hf ? null : checkpoint?.config?.context_len) ?? '';
    generation.value = current === 'grpo' ? $('#f-max_new_tokens').value : '';
    kind.value = current === 'hf-sft' ? 'sft' : current;
    previousKind = kind.value;
    format.value = kind.value === 'pretrain' ? 'txt' : 'jsonl';
    name.value = file.value = content.value = '';
    validated = saved = null;
    status.textContent = '';
    invalidate();
    dialog.showModal();
    $('#dataset-scroll').scrollTop = 0;
    refreshList();
  };
  dialog.oncancel = event => { if (inputs.disabled) event.preventDefault(); };
  close.onclick = () => dialog.close();
  inputs.oninput = invalidate;
  $('#dataset-pick').onclick = () => file.click();
  $('#dataset-clear').onclick = () => { file.value = ''; invalidate(); content.focus(); };
  overwrite.onchange = syncSave;
  validate.onclick = () => submit(false);
  save.onclick = () => submit(true);
  use.onclick = () => {
    dialog.close();
    if (saved.kind === 'pretrain') {
      guide.chosen = true;
      selectTab('guide', true);
      showGuideStep(2);
      $('#guide-2 h3').focus();
    } else {
      configurePosttraining(saved.kind, '', { dataset: saved.path });
      $('#f-dataset').focus();
    }
  };
}

function bindGuide() {
  bindKit();
  const savedCourse = store.get(guideCourseKey);
  guide.course = guideCourses.get(savedCourse) ?? null;
  $('#guide-course-buttons').replaceChildren(...Array.from(guideCourses, ([id, course]) =>
    h('button', { type: 'button', class: 'btn', 'data-guide-course': id, 'aria-pressed': String(id === savedCourse),
      'aria-describedby': 'guide-course-help guide-course-lock', onclick: () => applyGuideCourse(id, course) },
    `${course.name}を適用`)));
  if (guide.course) $('#guide-course-status').textContent = `前回のコース　${guide.course.name}。入力に反映するには再適用してください。`;
  renderGuideEstimate();
  $('#guide-merge').addEventListener('click', () => openMerge($('#guide-source').value.split('/')[0], 'merged'));
  guideSteps.forEach((name, i) => {
    $('#guide-steps').append(h('button', { class: 'btn', 'data-step': i + 1, 'aria-controls': `guide-${i + 1}` },
      h('b', null, `0${i + 1}`), name, h('small', null, '確認中')));
  });
  for (const button of $$('#panel-guide [data-step]')) button.addEventListener('click', () => {
    guide.chosen = true;
    showGuideStep(Number(button.dataset.step));
    $(`#guide-${guide.step} h3`).focus();
  });
  for (const button of $$('#panel-guide [data-open]')) button.addEventListener('click', () => openGuideTool(button.dataset.open));
  $('#guide-refresh').addEventListener('click', () => guide.job ? pollGuideJob() : refreshGuide());
  const dataset = $('#guide-dataset');
  const describe = () => {
    const demo = dataset.value.endsWith('-demo');
    $('#guide-docs').disabled = demo;
    $('#guide-description').textContent = {
      'tinystories-en': '平易な英語で、物語の続きを生成する練習に向いています。',
      'wiki-ja': '日本語の百科事典です。長い記事が多いため、少ない件数から試せます。',
      'bilingual-mix': '英語の物語と日本語の記事を交互に読み、両言語の表現を学びます。',
      'sft-demo': '質問とお手本の回答を組み合わせた会話です。',
      'dpo-demo': '同じ質問に対する良い回答と悪い回答のペアです。',
      'grpo-demo': '正解を自動判定できる計算問題です。',
    }[dataset.value] + (demo ? ' 工程 4 専用の 4 件です。コーパスは作りません。' : ' 初回はネット接続が必要です。既存のコーパスを置き換えます。');
  };
  dataset.addEventListener('change', describe);
  describe();
  for (const name of Object.keys(FALLBACK_PRESETS)) {
    const { total, trainBytes } = breakdown(presetConfig(name));
    $('#guide-preset').append(h('option', { value: name }, `${name} / ${fmtCount(total)} / ${fmtBytes(trainBytes)}`));
  }
  $('#guide-preset').addEventListener('change', syncGuideControls);
  $('#guide-run').addEventListener('input', (event) => { event.target.dataset.dirty = '1'; });
  const forms = {
    data: () => ({ name: dataset.value, max_docs: $('#guide-docs').disabled ? 5000 : $('#guide-docs').valueAsNumber }),
    tokenizer: () => ({ vocab_size: $('#guide-vocab').valueAsNumber }),
    pretrain: () => ({
      run_id: $('#guide-run').value, preset: $('#guide-preset').value,
      batch_size: $('#guide-batch').valueAsNumber, max_steps: $('#guide-max').valueAsNumber,
      compile: $('#guide-compile').checked,
    }),
  };
  for (const [kind, read] of Object.entries(forms)) {
    $(`#guide-${kind}`).addEventListener('submit', (event) => {
      event.preventDefault();
      guideJob(kind, read);
    });
  }
  for (const method of guideMethods) {
    const info = methods[method];
    const hf = method === 'hf-sft';
    $('.guide-methods').append(h('article', { class: 'panel stack' }, h('h4', null, info.name), ...methodDetails(info),
      h('button', { class: 'btn', 'data-method': method, onclick: hf ? () => configurePosttraining(method)
        : () => guideJob('data', () => ({ name: `${dataKind(method)}-demo` }), method) },
      hf ? 'HF SFT のフォームを開く' : '4 件のデモを準備してフォームへ設定')));
  }
  showGuideStep(1);
}

init();
