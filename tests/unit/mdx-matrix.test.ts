// R3 追補: validate-mdx の拒否マトリクス (mdx-condition.md の条件 4)。
// 入力は SPEC, criteria.md, x-contracts.md, mdx-condition.md のみ。実装は参照していない。
// X4 の手順に従い、os.tmpdir() 配下へ src/content と public を一度だけ複製し、
// 各ケースで 1 ファイルへ追記して validate-content.ts を --root 付きで実行する。
// 実ツリーは変更しない。各ケースは finally で必ず元の内容へ戻す。
import { spawn } from 'node:child_process';
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

const TEST_TIMEOUT_MS = 120_000;
const HOOK_TIMEOUT_MS = 120_000;
const SPAWN_TIMEOUT_MS = 100_000;
const TARGET_FILE_NAME = 'm3-attention.mdx';

const repoRoot = process.cwd();

interface RunResult {
  code: number | null;
  signal: string | null;
  stdout: string;
  stderr: string;
}

type Token = 'math' | 'BASE_URL';

interface ViolationCase {
  name: string;
  /** 追記するブロックの各行。先頭の前に空行を 1 行置く。 */
  lines: string[];
  /** lines の中で違反が始まる行の 0 始まりの添字。 */
  index: number;
  token: Token;
}

let tmpRoot = '';
let mdxPath = '';
let originalSource = '';

function runValidator(root: string): Promise<RunResult> {
  return new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      ['--import', 'tsx', 'scripts/validate-content.ts', '--root', root],
      { cwd: repoRoot, stdio: ['ignore', 'pipe', 'pipe'], timeout: SPAWN_TIMEOUT_MS },
    );
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on('data', (chunk: string) => {
      stderr += chunk;
    });
    child.on('error', reject);
    child.on('close', (code, signal) => {
      resolve({ code, signal: signal === null ? null : String(signal), stdout, stderr });
    });
  });
}

function describeRun(result: RunResult): string {
  return `exit=${String(result.code)} signal=${String(result.signal)}\nstderr:\n${result.stderr}\nstdout:\n${result.stdout}`;
}

function expectGreen(result: RunResult): void {
  expect(result.code, describeRun(result)).toBe(0);
}

/** 追記ブロックの先頭行の行番号 (1 始まり) と、追記後の全文を返す。 */
function appendBlock(lines: string[]): { content: string; startLine: number } {
  const prefix = originalSource.endsWith('\n') ? originalSource : `${originalSource}\n`;
  const startLine = `${prefix}\n`.split('\n').length;
  return { content: `${prefix}\n${lines.join('\n')}\n`, startLine };
}

async function runWithAppended(lines: string[]): Promise<{ result: RunResult; startLine: number }> {
  const { content, startLine } = appendBlock(lines);
  writeFileSync(mdxPath, content);
  try {
    const result = await runValidator(tmpRoot);
    return { result, startLine };
  } finally {
    writeFileSync(mdxPath, originalSource);
  }
}

async function assertRejectedThenGreen(testCase: ViolationCase): Promise<void> {
  const { result, startLine } = await runWithAppended(testCase.lines);
  const line = startLine + testCase.index;
  expect(result.code, describeRun(result)).not.toBeNull();
  expect(result.code, describeRun(result)).not.toBe(0);
  expect(result.stderr, describeRun(result)).toContain(testCase.token);
  expect(result.stderr, describeRun(result)).toMatch(
    new RegExp(`${TARGET_FILE_NAME.replace('.', '\\.')}:${String(line)}(?!\\d)`),
  );
  // 違反を取り除いた (元へ戻した) 状態は 0 に戻る。
  expectGreen(await runValidator(tmpRoot));
}

beforeAll(() => {
  tmpRoot = mkdtempSync(join(tmpdir(), 'llm-mdx-matrix-'));
  cpSync(join(repoRoot, 'src', 'content'), join(tmpRoot, 'src', 'content'), { recursive: true });
  cpSync(join(repoRoot, 'public'), join(tmpRoot, 'public'), { recursive: true });
  mdxPath = join(tmpRoot, 'src', 'content', 'modules', TARGET_FILE_NAME);
  originalSource = readFileSync(mdxPath, 'utf8');
}, HOOK_TIMEOUT_MS);

afterAll(() => {
  if (tmpRoot !== '') {
    rmSync(tmpRoot, { recursive: true, force: true });
  }
}, HOOK_TIMEOUT_MS);

// ---------------------------------------------------------------------------
// 数式フェンス (X6 / AC-G-07)
// ---------------------------------------------------------------------------

type Placement = 'top' | 'blockquote' | 'nested-blockquote' | 'list' | 'ordered-list' | 'blockquote-list' | 'jsx';

const PLACEMENTS: readonly Placement[] = [
  'top',
  'blockquote',
  'nested-blockquote',
  'list',
  'ordered-list',
  'blockquote-list',
  'jsx',
];

const FENCE_MARKERS: readonly { label: string; marker: string }[] = [
  { label: 'backtick', marker: '```' },
  { label: 'tilde', marker: '~~~' },
];

const MATH_BODIES: readonly { label: string; body: string }[] = [
  { label: 'valid KaTeX', body: 'x^{2} + y^{2}' },
  { label: 'invalid fraction', body: '\\frac{1}' },
];

function wrapFence(placement: Placement, inner: string[]): { lines: string[]; index: number } {
  switch (placement) {
    case 'top':
      return { lines: inner, index: 0 };
    case 'blockquote':
      return { lines: inner.map((l) => `> ${l}`), index: 0 };
    case 'nested-blockquote':
      return { lines: inner.map((l) => `> > ${l}`), index: 0 };
    case 'list':
      return { lines: ['- 項目', ...inner.map((l) => `  ${l}`)], index: 1 };
    case 'ordered-list':
      return { lines: ['1. 項目', ...inner.map((l) => `   ${l}`)], index: 1 };
    case 'blockquote-list':
      return { lines: ['> - 項目', ...inner.map((l) => `>   ${l}`)], index: 1 };
    case 'jsx':
      return { lines: ['<div>', '', ...inner, '', '</div>'], index: 2 };
  }
}

const mathCases: ViolationCase[] = [];
for (const placement of PLACEMENTS) {
  for (const { label: fenceLabel, marker } of FENCE_MARKERS) {
    for (const { label: bodyLabel, body } of MATH_BODIES) {
      const wrapped = wrapFence(placement, [`${marker}math`, body, marker]);
      mathCases.push({
        name: `math fence: ${fenceLabel}, ${placement}, ${bodyLabel}`,
        lines: wrapped.lines,
        index: wrapped.index,
        token: 'math',
      });
    }
  }
}

// ---------------------------------------------------------------------------
// 図の参照 (X4 / BASE_URL)
// ---------------------------------------------------------------------------

interface Target {
  element: string;
  attr: string;
}

const TARGETS: readonly Target[] = [
  { element: 'image', attr: 'href' },
  { element: 'image', attr: 'xlink:href' },
  { element: 'image', attr: 'xlinkHref' },
  { element: 'source', attr: 'src' },
  { element: 'source', attr: 'srcset' },
  { element: 'source', attr: 'srcSet' },
  { element: 'object', attr: 'data' },
  { element: 'embed', attr: 'src' },
  { element: 'use', attr: 'href' },
  { element: 'use', attr: 'xlink:href' },
  { element: 'use', attr: 'xlinkHref' },
  { element: 'video', attr: 'poster' },
];

const URL_CLASSES: readonly { label: string; value: string }[] = [
  { label: 'root-absolute', value: '/figures/matrix-a.png' },
  { label: 'hardcoded /llm-learning/', value: '/llm-learning/figures/matrix-a.png' },
  { label: 'relative', value: 'figures/matrix-a.png' },
  { label: 'absolute URL', value: 'https://example.com/figures/matrix-a.png' },
];

function singleLine(line: string, name: string): ViolationCase {
  return { name, lines: [line], index: 0, token: 'BASE_URL' };
}

const stringLiteralCases: ViolationCase[] = [];
for (const { element, attr } of TARGETS) {
  for (const { label, value } of URL_CLASSES) {
    stringLiteralCases.push(
      singleLine(`<${element} ${attr}="${value}" />`, `<${element} ${attr}> string literal, ${label}`),
    );
  }
}

const expressionLiteralCases: ViolationCase[] = TARGETS.map(({ element, attr }) =>
  singleLine(
    `<${element} ${attr}={"/figures/matrix-a.png"} />`,
    `<${element} ${attr}> JSX expression string literal`,
  ),
);

const arbitraryExpressionCases: ViolationCase[] = TARGETS.map(({ element, attr }) =>
  singleLine(`<${element} ${attr}={figureUrl} />`, `<${element} ${attr}> arbitrary expression`),
);

const ELEMENTS: readonly string[] = ['image', 'source', 'object', 'embed', 'use', 'video'];

const spreadCases: ViolationCase[] = ELEMENTS.map((element) =>
  singleLine(`<${element} {...figureProps} />`, `<${element}> spread attribute`),
);

const CASE_VARIANTS: readonly Target[] = [
  { element: 'IMAGE', attr: 'HREF' },
  { element: 'Source', attr: 'SrcSet' },
  { element: 'OBJECT', attr: 'Data' },
  { element: 'Embed', attr: 'SRC' },
  { element: 'USE', attr: 'XLINK:HREF' },
  { element: 'Video', attr: 'POSTER' },
];

const caseVariantCases: ViolationCase[] = CASE_VARIANTS.map(({ element, attr }) =>
  singleLine(`<${element} ${attr}="/figures/matrix-a.png" />`, `<${element} ${attr}> mixed case names`),
);

// ---------------------------------------------------------------------------
// テスト本体
// ---------------------------------------------------------------------------

describe('validate-content MDX rejection matrix', () => {
  it(
    'unmodified copy exits 0',
    async () => {
      expectGreen(await runValidator(tmpRoot));
    },
    TEST_TIMEOUT_MS,
  );

  it(
    'a harmless appended paragraph stays 0',
    async () => {
      const { result } = await runWithAppended(['補足として、ここでは短い段落を追記します。']);
      expectGreen(result);
      expectGreen(await runValidator(tmpRoot));
    },
    TEST_TIMEOUT_MS,
  );

  it.each(mathCases)(
    '$name',
    async (testCase) => {
      await assertRejectedThenGreen(testCase);
    },
    TEST_TIMEOUT_MS,
  );

  it.each(stringLiteralCases)(
    '$name',
    async (testCase) => {
      await assertRejectedThenGreen(testCase);
    },
    TEST_TIMEOUT_MS,
  );

  it.each(expressionLiteralCases)(
    '$name',
    async (testCase) => {
      await assertRejectedThenGreen(testCase);
    },
    TEST_TIMEOUT_MS,
  );

  it.each(arbitraryExpressionCases)(
    '$name',
    async (testCase) => {
      await assertRejectedThenGreen(testCase);
    },
    TEST_TIMEOUT_MS,
  );

  it.each(spreadCases)(
    '$name',
    async (testCase) => {
      await assertRejectedThenGreen(testCase);
    },
    TEST_TIMEOUT_MS,
  );

  it.each(caseVariantCases)(
    '$name',
    async (testCase) => {
      await assertRejectedThenGreen(testCase);
    },
    TEST_TIMEOUT_MS,
  );

  it(
    'temp source file is restored byte for byte',
    () => {
      expect(readFileSync(mdxPath, 'utf8')).toBe(originalSource);
    },
    TEST_TIMEOUT_MS,
  );
});
