# LLM-learning — Master Design & Implementation Specification (Steps 1 & 2)

> **Purpose**: Single Source of Truth for autonomous implementation (e.g. Codex `/goal`) in `/home/macha/workspace/llm-learning`.
> **Product**: **LLM-learning** — 日本語中心（標準英語専門用語併記）の Frontier LLM 研究・開発学習プラットフォーム。第一原理（1から）を出発点に、主要クラウド LLM 運営企業（OpenAI / Anthropic / Google DeepMind 等）の研究者・開発者として業務に携われる水準の知識・実装力・診断力・定量感覚を養成する。
> **Synthesized from**: Claude Fable 5.2 (Curriculum & Acceptance SPEC) + Gemini Carbon (IA, Labs & Design System) + GPT-6.3 Astra (Architecture, Isolated Runtime & QA Strategy).

---

## 0. Execution Scope & Guardrails for `/goal`

本設計書は **ビルド Phase 1（MVP）を2ステップ（Step 1: Milestone 1A → Step 2: Milestone 1B）** で構築するための完全仕様である。

### 実行順序とハード制約
1. **Step 1（Milestone 1A）を先に完全実装し、Gate 1A（全自動テスト・ビルド・E2E・視覚確認）を通過・git commit してから Step 2（Milestone 1B）へ進むこと。**
2. **テスト改ざん厳禁**: `assert` 削除、許容誤差の緩和、`test.skip` / `.only`、`TODO` の残置を禁止する。
3. **合成ダミーデータ禁止**: 数値参照フィクスチャ、スケーリング実験データ、M5 Bug Zoo の学習曲線は `scripts/generate-reference.py`（固定 seed の Python / NumPy 実計算・実学習）で生成・固定化し、手書きダミー配列を使わない。
4. **Local-First & GitHub Pages 配信仕様**: MVP では認証・外部 API サーバーを持たず、**GitHub Pages（Project Pages: `https://machaniconico.github.io/llm-learning/`）** での静的配信を前提とする。`astro.config.mjs` で `site` と `base: '/llm-learning'`（ローカル検証やカスタムドメイン向けに環境変数 `PUBLIC_BASE_PATH` 切替可）を正しく設定し、すべての内部リンク・画像・`public/fixtures/`・`runner/` パスは `import.meta.env.BASE_URL` 経由で解決すること（ルート `/` ハードコード禁止）。`.github/workflows/deploy.yml`（`actions/configure-pages`, `actions/upload-pages-artifact`, `actions/deploy-pages`）および `public/.nojekyll` を同梱する。学習データは IndexedDB（Dexie）＋ JSON エクスポート/インポートで永続化する。
5. **Anti-Slop ハード制約**: UI テキスト・見出し・教材本文のすべてで **Em-dash（`—`）を禁止**（読点・コロン・括弧を使用）、**`Inter` フォント不使用**、**絵文字 UI アイコン禁止**（Lucide `1.5px` stroke に統一）、3等分フィーチャーカード列禁止。

---

## 1. System Architecture & Technology Stack

### 1.1 Tech Stack

| Layer | Technology | Rules & Notes |
|---|---|---|
| Package Manager | `pnpm` | Lockfile 固定 |
| Web Framework | **Astro 5** + **React 19 Islands** | 教材本文・数式・コードは静的 HTML、インタラクティブ領域のみ React Island 化 |
| Language | **TypeScript (`strict: true`, `noUncheckedIndexedAccess: true`)** | テンソル形状・Worker 通信・manifest 検証を型安全に保つ |
| Content / Math / Code | `@astrojs/mdx`, `remark-math`, `rehype-katex`, **Shiki** | ビルド時レンダリング。数式構文エラー 0 件を CI で強制 |
| Styling & UI | **Tailwind CSS** + CSS Custom Properties + **Radix UI** + **Lucide** | トークン駆動、キーボード完全操作・ARIA 準拠 |
| Visualization | SVG + `d3-scale` / `d3-shape` + Canvas 2D | 数値表示は `font-variant-numeric: tabular-nums` 必須 |
| Code Editor | **CodeMirror 6** (`@codemirror/lang-python` 等) | 演習表示領域に近づいたタイミングで遅延ロード |
| Numerics & Worker | **純 TypeScript (`Float64Array`)** + Dedicated Web Worker | `src/numerics/` は DOM/React 非依存（Node.js で直接テスト可能） |
| Python Sandbox | **Pyodide + NumPy**（隔離 `runner/` iframe + Dedicated Web Worker） | 初回演習実行時に完全遅延ロード。タイムアウト時 `worker.terminate()` で復帰 |
| State & Persistence | **Nano Stores** + **Dexie (IndexedDB)** + **Zod** | Island 間共有・トランザクション保存・バージョン付き JSON 往復 |
| Testing & QA | **Vitest** + **fast-check** + **Playwright** + **@axe-core/playwright** + ESLint + Prettier | Unit / Numerical / Property / Mutant / Integration / E2E / A11y |

### 1.2 Architectural Boundaries

```mermaid
flowchart TB
    subgraph Build["Static Build & CI Validation"]
        MDX["src/content/modules/*.mdx"]
        META["Manifest / Quizzes / Exercises / Glossary / Notation"]
        VAL["Zod + DAG Acyclic + Notation Lint + KaTeX Check"]
        ASTRO["Astro Static Build (KaTeX + Shiki)"]
        MDX --> VAL
        META --> VAL
        VAL --> ASTRO
    end

    subgraph Browser["Browser Runtime (Local-First)"]
        SHELL["3-Pane Workbench (TopBar / DAG Sidebar / Context Rail)"]
        ISLANDS["React Islands (Labs / Quiz / Estimate / Defend / SRS)"]
        STORE["Nano Stores (Track Lens / Progress / Notation Inspector)"]
        NUM["src/numerics (Pure TS Float64Array)"]
        SW["Dedicated Simulation Web Worker"]
        IDB[("IndexedDB via Dexie + JSON Export/Import")]

        SHELL --> ISLANDS
        ISLANDS <--> STORE
        ISLANDS --> NUM
        ISLANDS --> SW
        STORE <--> IDB
    end

    subgraph Runner["Isolated Python Runner (runner/)"]
        IFRAME["Sandboxed iframe (Dedicated Origin / CSP)"]
        PYW["Pyodide + NumPy Web Worker"]
        IFRAME --> PYW
    end

    ASTRO --> SHELL
    ISLANDS <-->|"MessageChannel (Zod validated)"| IFRAME
```

**依存禁止ルール**:
- `src/domain/` と `src/numerics/` は React / DOM / `window` / IndexedDB を一切 import しない。
- `src/components/` と `src/labs/` は数値アルゴリズムを独自実装せず `src/numerics/` または `src/runtime/` を呼ぶ。
- `eval()` / `new Function()` による学習者コード実行は全面禁止。

### 1.3 Directory Structure

```text
llm-learning/
├── .github/workflows/
│   ├── ci.yml
│   └── deploy.yml                  # GitHub Pages 自動デプロイ
├── public/
│   ├── .nojekyll
│   ├── fonts/
│   └── fixtures/                   # M5 Bug Zoo 実学習曲線・M7 スケーリング実測データ等
├── runner/                         # 隔離 Python 実行用独立エントリ
│   ├── index.html
│   ├── bridge.ts
│   └── python.worker.ts
├── scripts/
│   ├── validate-content.ts         # AC-G-01, AC-G-07 (manifest, 5段ラダー, 数式, 英語併記)
│   ├── validate-dag.ts             # AC-G-02 (DAG 非循環, 参照整合性, 用語初出定義)
│   └── generate-reference.py       # NumPy 参照フィクスチャ & Bug Zoo 実学習データ生成
├── src/
│   ├── content.config.ts
│   ├── content/
│   │   ├── modules/                # m1-autograd.mdx 〜 m8-eval-statistics.mdx, mini-capstone.mdx
│   │   ├── quizzes/                # diagnostic-30q.json, module quizzes
│   │   ├── exercises/              # Python labs (starterCode, referenceSolution, hiddenTests, mutants[>=5])
│   │   ├── flashcards/             # SRS 初期カード
│   │   └── glossary/               # notation.json (統一記号台帳), terms.json, papers.json
│   ├── curriculum/
│   │   ├── tracks.ts               # Unified / Researcher / Systems / Post-training 定義
│   │   └── lab-registry.ts         # React Lab 動的 import レジストリ
│   ├── domain/
│   │   ├── curriculum/             # dag.ts, notation.ts, diagnostic-router.ts
│   │   ├── assessment/             # estimate-grader.ts, prediction-gate.ts, quiz-scorer.ts
│   │   ├── progress/               # mastery-fsm.ts (locked..mastered + 降格)
│   │   └── srs/                    # scheduler.ts (固定段階 + reviewEvents ログ)
│   ├── numerics/
│   │   ├── matrix.ts
│   │   ├── softmax.ts
│   │   ├── attention.ts
│   │   ├── rope.ts
│   │   ├── autograd.ts
│   │   ├── bpe.ts
│   │   ├── gpt.ts                  # パラメータ会計 (124,439,808) & Shape 追跡
│   │   ├── optimizer.ts            # AdamW, warmup+cosine, grad clip
│   │   ├── sampling.ts             # temp, top-k, top-p, KV cache counter
│   │   ├── cost-models.ts          # 6ND, VRAM, KV Cache, Scaling fit
│   │   └── stats.ts                # SE, bootstrap CI, paired/unpaired test, power
│   ├── runtime/
│   │   ├── protocol.ts             # Zod 検証付き Worker / Runner メッセージ定義
│   │   ├── simulation.worker.ts
│   │   ├── python-client.ts
│   │   └── resource-budget.ts      # 事前メモリ計算・上限チェック
│   ├── persistence/
│   │   ├── database.ts             # Dexie スキーマ & トランザクション
│   │   ├── migrations.ts
│   │   └── backup.ts               # バージョン付き JSON Export/Import (Zod検証)
│   ├── stores/
│   │   └── learning-store.ts       # Nano Stores (track, progress, notationInspector, srsDue)
│   ├── styles/
│   │   ├── tokens.css
│   │   ├── typography.css
│   │   └── global.css
│   ├── layouts/
│   │   └── WorkbenchLayout.astro
│   ├── components/
│   │   ├── ui/                     # Radix ラッパー (Tabs, Slider, Dialog, Popover, SplitPane)
│   │   ├── navigation/             # TopBar, CurriculumSidebar, ContextRail, CommandPalette
│   │   ├── lesson/                 # LessonSpine, AnnotatedMath, MathCodeBridge, PredictionGate, EstimateDrill, DefendRubric, PitfallsBox, PaperLineage
│   │   ├── quiz/                   # QuizRunner (確信度付き), DiagnosticTest, CapstoneForm
│   │   └── editor/                 # PythonExercise (CodeMirror 6 + Runner 制御)
│   ├── labs/
│   │   ├── attention/AttentionRoPELab.tsx
│   │   ├── autograd/AutogradGraphLab.tsx
│   │   ├── bpe/BpeStepperLab.tsx
│   │   ├── gpt/ShapeAndParamLab.tsx
│   │   ├── bugzoo/BugZooLab.tsx
│   │   ├── sampling/SamplingKvLab.tsx
│   │   ├── scaling/ScalingBudgetLab.tsx
│   │   └── evals/EvalStatsLab.tsx
│   └── pages/
│       ├── index.astro             # 100dvh 収容ダッシュボード + DAG ロードマップ
│       ├── learn/[...slug].astro   # 各モジュール学習ページ
│       ├── diagnostic.astro        # 30問診断テスト
│       ├── capstone.astro          # ミニ Capstone 提出・評価
│       ├── review.astro            # Daily Calibration (SRS 復習)
│       ├── reference.astro         # 用語集・統一記号台帳・論文マップ
│       └── progress.astro          # 進捗・較正曲線・JSON バックアップ/復元
├── tests/
│   ├── unit/                       # FSM, 見積り採点, 予測先行, SRS, DAG, 診断, JSON往復
│   ├── numerical/                  # NumPy 参照一致, fast-check プロパティ, Mutant 全殺傷
│   ├── fixtures/                   # generate-reference.py 生成 JSON
│   └── e2e/                        # Playwright (E01〜E14, 縦貫完走, a11y)
├── astro.config.mjs
├── tsconfig.json
├── vitest.config.ts
├── playwright.config.ts
└── package.json
```

---

## 2. Information Architecture, UX & Design System Specification

### 2.1 Visual & Typography Tokens (`ui-ux-pro-max` + `genom` Compliant)

- **Theme**:
  - **Light（既定: Technical Monograph Paper）**: Base `#FBFBF9` / Recessed Lab `#F3F3EE` / Border `#E2E2DC` / Ink Primary `#16181D` / Ink Muted `#525866`
  - **Dark（切替可: Precision Profiler Slate）**: Base `#0E1116` / Elevated Lab `#151A22` / Border `#262D3A` / Ink Primary `#ECEFF4` / Ink Muted `#949EAE`
- **Color Lock**:
  - Primary Accent: **Signal Cobalt**（Light `#1D4ED8` / Dark `#60A5FA`）単一ロック
  - Warning / Overflow / Loss Spike: **Vermilion**（Light `#C2410C` / Dark `#FB923C`）
  - Semantic Variable Colors（KaTeX下線・SVG図解・コードハイライトで完全一致させる）:
    - `Query`: Cobalt / `Key`: Amber / `Value`: Teal / `Bottleneck`: Vermilion（色覚多様性対応としてラベル・線種を必ず併用）
- **Typography（`Inter` 不使用）**:
  - Headings: `Space Grotesk` (or `Geist`) + `IBM Plex Sans JP` (600), `letter-spacing: -0.01em`, `text-wrap: balance`
  - Body: `Geist` + `IBM Plex Sans JP` (400/500), `16px`, `line-height: 1.8`, `max-width: 66ch`
  - Code & Metrics: `JetBrains Mono` (`13.5px`, `line-height: 1.6`), 数値メトリクスは `font-variant-numeric: tabular-nums` 必須
  - Math: KaTeX (`1.05em`), 長い数式はブロック内 `overflow-x: auto`
- **Shape & Motion Lock**:
  - Border radius: パネル/カード `6px`、ボタン/入力/タブ `4px`
  - 高頻度操作（`Cmd+K` 検索、SRS `1-4` 回答、タブ切替）のアニメーションは `0ms`〜`120ms`（キーボード起点は `0ms`）。`prefers-reduced-motion: reduce` 厳守。

### 2.2 3-Pane Workbench & Track Switcher

1. **Top Utility Bar（高さ `56px` 固定）**:
   - 左: `LLM-learning` ロゴ + パンくず（例: `Phase 1 > M3: Attention`）
   - 中央: Track Switcher（`Unified` / `Researcher` / `Systems`）— 同一 URL に対するレンズ切替。`?track=unified|research|systems` とスクロールアンカーを保持する。
   - 右: `Cmd/Ctrl + K` 横断検索ボタン（用語・記号・論文・モジュール検索）、SRS 復習バッジ（`Review: N`）、テーマ切替。
2. **Left Sidebar（幅 `260px`、折りたたみ可、モバイル Drawer）**:
   - Curriculum DAG ツリー（`role="tree"` + 矢印キー移動）。4段階状態ドット（未着手 / 進行中 / Passed / Retained・Mastered）を表示。前提未達でも閲覧はブロックせず不足前提を明示する。
3. **Right Context Rail（幅 `240px`、1280px 未満は Drawer）**:
   - 上段: 6段階ページ構成（Intuition / Derive / Lab / Implement / Break & Pitfalls / Estimate & Defend）の現在位置インジケータ。
   - 下段: **Reference Inspector**（本文中の数式記号や専門用語をクリックした際に、画面遷移なしで定義・テンソル形状・英語原語をピン留め表示）。
4. **Top Page Viewport 規律（`/`）**:
   - 初回アクセス時 `100dvh` 以内に「2行以内のコンセプト宣言」「学習再開カードまたは診断テスト開始 CTA」「インタラクティブ DAG ロードマップ全体像」を収める。

### 2.3 Canonical 6-Stage Lesson Spine × 5-Step Ladder

全8モジュール（M1〜M8）は必ず以下の構成と **5段ラダー（①Derive / ②Implement / ③Break & Ablate / ④Estimate / ⑤Defend）** をすべて備える。説明ブロック（目安400字以内）の直後に操作または設問を配置する。

1. **Stage A: Intuition & Motivation** — 素朴解の破綻点、前提知識ピル。
2. **Stage B: Derive & Tensor Ledger（①導出）** — 統一記号台帳準拠 KaTeX 数式 + Shape & Cost 表 + 導出ステップ展開 + 穴埋め導出チェック。
3. **Stage C: Interactive Lab（予測先行実験）** — Guided Micro-Mission 付きシミュレータ。アブレーション系は予測入力前には結果を開示しない。
4. **Stage D: Math-to-Code & Implement（②実装）** — `Pure NumPy/PyTorch` / `Production` / `Kernel Intuition` タブ切替 + CodeMirror 6 + Pyodide 隠しテスト採点。
5. **Stage E: Break, Ablate & Pitfalls（③破壊診断）** — 壊れた実装・異常曲線の原因特定、予測先行アブレーション、実務の落とし穴、原典論文系譜（2件以上、節・式番号つき）。
6. **Stage F: Estimate, Defend & Mastery Check（④見積り・⑤防衛・SRS）** — 対数誤差採点 Fermi ドリル、設計防衛ルーブリック（自己評価＋模範解答差分）、確信度付き確認クイズ → SRS キュー自動登録。

---

## 3. Core Data Models & Learning Science Contracts

### 3.1 Module Manifest Schema (`src/content.config.ts`)

```ts
export const moduleManifestSchema = z.object({
  id: z.string(), // e.g. "M3-ATTN"
  slug: z.string(),
  revision: z.number().int().positive(),
  phase: z.number().int().min(0).max(6),
  title: z.string(),
  titleEn: z.string(),
  tracks: z.array(z.enum(["common", "research", "systems", "post-training"])).min(1),
  prerequisites: z.array(z.string()),
  objectives: z.array(z.object({
    id: z.string(),
    description: z.string(),
    competency: z.enum(["C1", "C2", "C3", "C4", "C5", "C6"]),
  })).min(3),
  ladder: z.object({
    derive: z.object({ itemIds: z.array(z.string()).min(1) }),
    implement: z.object({ exerciseId: z.string() }),
    debug: z.object({ caseIds: z.array(z.string()).min(1), predictionRequired: z.literal(true) }),
    estimate: z.object({ drillIds: z.array(z.string()).min(1), toleranceLog10: z.number().default(0.18) }),
    defend: z.object({ promptIds: z.array(z.string()).min(1) }),
  }),
  labIds: z.array(z.string()).min(1),
  sources: z.array(z.object({
    ref: z.string(),
    pointer: z.string(), // e.g. "§3.2.1, Eq.1"
  })).min(2),
  timeBudgetMin: z.number().int().positive(),
  tier: z.enum(["A", "B", "C"]),
});
```

### 3.2 Mastery State Machine (`src/domain/progress/mastery-fsm.ts`)

- 状態遷移：`locked → available → in_progress → passed → retained → mastered`
- `passed` 条件：5段ラダー全段通過（Derive 完了、Implement 隠しテスト100%、Debug 合格基準達成、Estimate 合格、Defend 記述完了、確認クイズ80%以上）。
- `retained` 条件：`passed` から **7日以上経過後** の遅延再テストに合格。不合格なら `passed` に留まる（`retained` 状態から失敗した場合は `passed` へ降格）。
- `mastered` 条件：`retained` から **30日以上経過後** の遅延再テストに合格。不合格なら `passed` へ降格。
- 単体テストでは偽時計（`nowMs` 注入）で全遷移・降格を検証する（**AC-G-08**）。

### 3.3 Estimate Grader (`src/domain/assessment/estimate-grader.ts`)

- 入力：`{ answer: number, expected: number, unit: string, expectedUnit: string, assumption: string }`
- ルール：
  - `assumption.trim().length === 0` は受理不可（仮定記入必須）。
  - `answer <= 0` または `NaN` / `Infinity`、または `unit !== expectedUnit`（換算不能）は `incorrect`。
  - `err = Math.abs(Math.log10(answer / expected))`
  - `err <= 0.18`（約1.5倍以内）→ `correct`
  - `0.18 < err <= 0.5` → `partial`
  - `err > 0.5` → `incorrect`
- 境界値（`0.18`, `0.5`, 負値, `0`, 単位違い）の単体テスト必須（**AC-G-10**）。

### 3.4 Prediction Gate (`src/domain/assessment/prediction-gate.ts`)

- シミュレータのアブレーション結果や実験結果は、`submitPrediction(experimentId, predictionText, choice, timestampMs)` が記録されるまで `getExperimentResult(experimentId)` が `null` / エラーを返す契約とする（**AC-G-09**）。
- 記録された `predictedAt <= revealedAt` の順序を保証する。

### 3.5 SRS Scheduler & IndexedDB Persistence

- **固定段階スケジューラ（Phase 1）**：間隔 `[1, 3, 7, 14, 30, 60, 120]` 日。
  - `again`: 10分後、段階0へリセット、`lapses++`
  - `hard`: 1日後、段階維持
  - `good`: 次の段階へ進む
  - `easy`: 2段階進む（上限120日）
  - 確認クイズで「正解だが自信なし（迷った）」と回答した項目も自動的に SRS キューへ登録する。
- **Dexie Tables**: `moduleProgress`, `quizAttempts`, `exerciseAttempts`, `codeDrafts`, `labProgress`, `predictionLogs`, `reviewCards`, `reviewEvents`, `capstoneSubmissions`, `settings`, `meta`。
- **Backup**: `exportAllData()` / `importAllData(json)` は `schemaVersion` 付き JSON を Zod 検証し、往復完全一致をテストする（**AC-G-12**）。

### 3.6 Isolated Pyodide Runner & Resource Budgets (GitHub Pages Compatible)

- GitHub Pages の単一オリジン制約下でも安全に隔離するため、`public/runner/index.html`（またはビルド出力 `dist/runner/`）を **`sandbox="allow-scripts"`（`allow-same-origin` を付与しない opaque origin）** の iframe として起動し、親画面の IndexedDB / localStorage / Cookie へ直接アクセスできない構造にする。iframe 内で Dedicated Web Worker を起動して Pyodide + NumPy を遅延ロードし、親画面とは `MessageChannel` 越しに Zod 検証済みメッセージのみで通信する（`allow-same-origin` なしでの Worker 起動制約があるブラウザでは `Blob` Worker または専用サブドメイン設定へフォールバック可能にし、Step 1 の実ブラウザ E2E で必ず動作検証する）。
- GitHub Pages はカスタム HTTP レスポンスヘッダ（COOP/COEP 等）を設定できないため、`SharedArrayBuffer` に依存しない Pyodide 実行方式（`postMessage` / `MessageChannel` + タイムアウト時 `worker.terminate()`）を採用する。
- **リソース予算**：
  - Python コードサイズ上限 `64 KiB`、stdout/stderr 合計上限 `32 KiB`、実行タイムアウト `5000 ms`（初期化完了後から計測）。
  - タイムアウトまたはユーザー停止ボタン押下時は `worker.terminate()` で即座に強制終了し、新規 Worker を再生成して再実行可能にする（無限ループ復帰 E2E 必須）。
  - TS Simulation Worker：タイムアウト `3000 ms`、作業領域上限 `32 MiB` 事前見積り、最新 `requestId` のみ描画。

---

## 4. Two-Step Implementation Plan & Acceptance Criteria

### Step 1: Milestone 1A — Vertical Slice Foundation + M3 Attention

**ゴール**: プラットフォームの全技術リスク（Astro/MDX/KaTeX/Shiki、3ペイン・ワークベンチ、DAG/記号台帳、純TS数値計算＋NumPy参照テスト、Worker、隔離 Pyodide 実行＋無限ループ復帰、IndexedDB/JSON往復、5段ラダー全コンポーネント）を **M3: Attention モジュール** 1本で縦断開通させる。

#### Step 1 成果物チェックリスト
1. **Project & CI / GitHub Pages 基盤**: `package.json`, `tsconfig.json`, `astro.config.mjs`（`site` + `base` 対応）, `vitest.config.ts`, `playwright.config.ts`, `.github/workflows/ci.yml`, `.github/workflows/deploy.yml`, `public/.nojekyll`。
2. **Design System & 3-Pane Shell**: `tokens.css` / `typography.css`, `WorkbenchLayout.astro`, `TopBar`（Track Switcher + `Cmd+K` + SRS バッジ + Theme 切替）, `CurriculumSidebar`（DAG ツリー）, `ContextRail`（6段階インジケータ + Reference Inspector）, トップページ `/`（100dvh DAG ロードマップ）。
3. **Content & Validation Scripts**: `src/content.config.ts`, `src/content/glossary/notation.json`, `scripts/validate-content.ts`, `scripts/validate-dag.ts`。
4. **Domain & Persistence**: `dag.ts`, `mastery-fsm.ts`, `estimate-grader.ts`, `prediction-gate.ts`, `scheduler.ts`, `database.ts`, `backup.ts`, `learning-store.ts`。
5. **Numerics & Runtime**: `matrix.ts`, `softmax.ts`, `attention.ts`, `rope.ts`, `cost-models.ts`, `simulation.worker.ts`, `runner/`（Pyodide + NumPy 隔離実行）、`scripts/generate-reference.py`（M3 参照フィクスチャ生成）。
6. **M3: Attention 完全実装（5段ラダー全段）**:
   - `src/content/modules/m3-attention.mdx`
   - `src/labs/attention/AttentionRoPELab.tsx`（MHA/MQA/GQA/MLA 切替、Tensor Flow & Shape Inspector、RoPE 2D 回転＆距離減衰カーブ、KV Cache vs Weights 天秤バー、Guided Micro-Mission）
   - `src/content/exercises/m3-attention.json`（参照解 + 隠しテスト + mutant 5種以上）
7. **周辺ページ最小稼働**: `/learn/m3-attention`, `/review`, `/reference`, `/progress`。

#### Gate 1A（Step 1 完了条件 — すべて終了コード 0）
- `pnpm format:check && pnpm lint && pnpm typecheck`
- `pnpm content:validate && pnpm curriculum:validate`
- `pnpm test:unit`（FSM 偽時計、見積り境界値、予測先行、SRS、JSON 往復、DAG 非循環）
- `pnpm test:numerical`（M3: **AC-M3-01〜06** — float64 `1e-10` 一致、因果性 `1e-12`、行和 `1±1e-6`、置換同変性、見積り `4 GiB`、fast-check プロパティ、M3 mutant 5種全殺傷）
- `pnpm build`
- `pnpm test:e2e`（`base` パス `/llm-learning/` 配下での初回訪問→M3到達、Attention Lab 同期、Pyodide 正解/誤答/無限ループ復帰、進捗リロード復元、JSON Export/Import、モバイル 390px、axe-core a11y Critical/Serious 0件）
- Light / Dark × 1440px / 390px のスクリーンショット確認（Em-dash 不在・絵文字アイコン不在・横揺れなし）。

---

### Step 2: Milestone 1B — Full MVP (8 Vertical Modules M1〜M8 + Diagnostic + Mini Capstone)

**ゴール**: Phase 0〜4 を縦貫する残り7モジュール（M1, M2, M4, M5, M6, M7, M8）、診断テスト（30問）、ミニ Capstone をすべて Step 1 の共通契約（manifest / 5段ラダー / mutant 5種以上 / 参照テスト）で完全実装し、ビルド Phase 1 MVP を完成させる。

#### Step 2 成果物チェックリスト
1. **Numerics & Reference Data 拡張**:
   - `src/numerics/`: `autograd.ts`, `bpe.ts`, `gpt.ts`, `optimizer.ts`, `sampling.ts`, `stats.ts`
   - `scripts/generate-reference.py` 拡張：M1〜M8 の参照フィクスチャ生成、**M5 Bug Zoo 8症例の実学習曲線データ**（決定論的 seed で実学習）、**M7 スケーリング実測データ**、**M8 相関付き2モデル評価データ**を生成し `public/fixtures/` および `tests/fixtures/` に固定化。
2. **残り7モジュール + 専用インタラクティブラボ**:
   - **M1 Autograd (`m1-autograd.mdx` + `AutogradGraphLab.tsx`)**
   - **M2 Byte-level BPE (`m2-bpe.mdx` + `BpeStepperLab.tsx`)**
   - **M4 Transformer Block & GPT (`m4-transformer-gpt.mdx` + `ShapeAndParamLab.tsx`)**
   - **M5 学習ループ & Bug Zoo (`m5-training-bugzoo.mdx` + `BugZooLab.tsx`)**
   - **M6 Sampling & KV Cache (`m6-sampling-kvcache.mdx` + `SamplingKvLab.tsx`)**
   - **M7 見積り & スケーリング則 (`m7-scaling-estimation.mdx` + `ScalingBudgetLab.tsx`)**
   - **M8 評価の統計 (`m8-eval-statistics.mdx` + `EvalStatsLab.tsx`)**
3. **診断テスト（30問）**: `/diagnostic`（`diagnostic-30q.json` + `diagnostic-router.ts` でルール表どおり開始地点へ振り分け）。
4. **ミニ Capstone**: `/capstone`（`mini-capstone.mdx` + `CapstoneForm.tsx` — 報告スキーマ検証、乖離1.5倍超時の原因記述必須化、防衛5問ルーブリック自己評価＋模範解答差分）。

#### Global Acceptance Criteria（AC-G-01〜13）

| ID | 仕様 | 検証手段 |
|---|---|---|
| **AC-G-01** | 全8モジュールが manifest スキーマに適合（5段すべて、目的3つ以上、出典2件以上） | `pnpm content:validate` |
| **AC-G-02** | DAG 非循環。専門用語初出に上流または当該モジュール内の定義が存在 | `pnpm curriculum:validate` |
| **AC-G-03** | 全 lab の参照解が隠しテストを 100% 通過 | `pnpm test:numerical` |
| **AC-G-04** | 各 lab に既知誤実装（mutant）5個以上を同梱し、隠しテストが全 mutant を落とす | `pnpm test:numerical` |
| **AC-G-05** | 同一 seed で採点結果が3回連続一致（Chromium / Firefox 両確認） | `pnpm test:e2e` |
| **AC-G-06** | Tier A 隠しテストが1 lab あたり 10秒以内に完了 | 性能計測テスト |
| **AC-G-07** | KaTeX レンダリングエラー 0件、初出専門用語に英語併記 | `pnpm content:validate` |
| **AC-G-08** | 習得状態機械の全遷移（7日/30日遅延テスト・降格）が仕様通り | `pnpm test:unit` (偽時計) |
| **AC-G-09** | 予測先行の強制（予測送信前に結果 API が値を返さず、時刻順序を保証） | `pnpm test:unit` + E2E |
| **AC-G-10** | 見積り採点関数が境界値（`0.18`, `0.5`, 負値, `0`, 単位違い）で仕様通り | `pnpm test:unit` |
| **AC-G-11** | 診断テスト（30問）がルール表どおり開始地点へ振り分け | `pnpm test:unit` |
| **AC-G-12** | 学習記録 JSON エクスポート/インポートが往復一致 | `pnpm test:unit` + E2E |
| **AC-G-13** | スクリプト化学習者が参照解で「診断→M1…M8→ミニ Capstone」を完走 | `pnpm test:e2e` |

#### Module-Specific Acceptance Criteria（M1〜M8 & Mini Capstone）

- **M1 Autograd (`AC-M1-01..05`)**:
  - `Value` の `+ * ** tanh relu exp` と `backward` がランダム式グラフ20個で中心差分と相対誤差 `< 1e-6`（float64）。
  - 同一ノード再利用（`a*a + a`）で勾配累積。
  - mutant（`=` 上書き、トポロジカル順欠落、tanh 微分誤り等5種以上）全殺傷。
  - 計算グラフ可視化の forward/backward 値が参照と `1e-9` 以内。壊れた実装3件の原因特定（3/3 合格）。
- **M2 Byte-level BPE (`AC-M2-01..05`)**:
  - 初期語彙256。日本語・絵文字・結合文字含むランダム UTF-8 1,000件で `decode(encode(s)) === s`（seed 固定）。
  - 固定コーパス先頭200 merge が参照と完全一致（同頻度は `(left_id, right_id)` 辞書順最小）。
  - `encode` が merge 順位昇順で50件の固定入力で完全一致。ステップ可視化の語彙サイズ・bytes/token 一致。見積り（`V×d`, 日本語 merge 前約3トークン/文字）。
- **M3 Attention (`AC-M3-01..06`)**:
  - `scaled_dot_product_attention` と multi-head forward が参照と `1e-10` 以内（float64）。
  - 因果性：位置 `j > i` 摂動で位置 `i` 出力差 `<= 1e-12`。行和 `1±1e-6`、位置表現なし置換同変性。
  - 導出穴埋め（内積分散 `d_k` → `√d_k` 除算）。見積り：`B=1, h=32, n=8192, fp16` → `32×8192²×2 B = 4 GiB`。ヒートマップ任意入力＆マスク切替整合。
- **M4 Transformer & GPT (`AC-M4-01..05`)**:
  - `count_params(GPT-2 small, weight tying=true) === 124,439,808` かつ内訳完全一致（`wte 38,597,376`, `wpe 786,432`, `block 7,087,872×12`, `ln_f 1,536`）。
  - 小型固定重み logits が参照と `1e-4` 以内（float32）。規定初期化で初期 loss が `ln V ± 0.1`（20バッチ平均）。
  - 任意 `(B,T,d,h,L)` の Shape 追跡一致。アブレーション3種（residual 除去 / LN 除去 / post-LN 化）が予測先行＋実学習記録で動作。
- **M5 学習ループ & Bug Zoo (`AC-M5-01..06`)**:
  - AdamW（分離型 weight decay, bias 補正）10ステップが参照と `1e-10` 以内（L2 勾配加算は mutant で落とす）。
  - warmup+cosine LR が `{0, warmup/2, warmup, 中間, 最終}` で一致、global-norm clip 一致。
  - Tier A 単一バッチ過学習が500ステップ以内 `loss < 0.05`。
  - Bug Zoo 8症例（LR 過大、`zero_grad` 忘れ、causal mask 欠落、target ずれ、softmax 軸誤り、位置表現欠落、train/val リーク、warmup なし）を実学習記録で構成（初回 6/8 以上合格＋確定用最小実験設問）。
- **M6 Sampling & KV Cache (`AC-M6-01..06`)**:
  - temperature / top-k / top-p のフィルタ後確率分布が参照と `1e-12` 以内。top-p は累積確率 `>= p` の最小集合、`T→0` で argmax 一致。
  - KV cache あり/なしの全ステップ logits が `1e-5` 以内一致。計装カウンタで計算回数 `T(T+1)/2` vs `T`。
  - 見積り：`L=32, d=4096, GQA なし, fp16, 4096 tokens` → `2 GiB/系列`。シミュレータ数値一致。
- **M7 見積り & スケーリング則 (`AC-M7-01..05`)**:
  - 計算機が既知10構成と一致。パラメータ化 Fermi ドリル30テンプレート以上（仮定つき参照解）。
  - 基準問題：7B パラメータ、140B トークン → `6ND = 5.88e21 FLOPs`、312 TFLOPS・稼働率40%で約1.3万 GPU 時間。
  - スケーリング実測データへの冪則フィット指数が参照と `±0.02` 以内。時間制限モード（10問15分）＋較正曲線表示。
- **M8 評価の統計 (`AC-M8-01..05`)**:
  - SE `√(p(1-p)/n)` 実装（`n=500, p=0.80` → `0.0179`）。
  - bootstrap CI が seed 固定 2,000回シミュレーションで被覆率 `93〜97%`。
  - 同梱相関データで対応なし非有意・対応あり有意を再現。
  - 検出力計算：`p≈0.8`, 2pt 差, 対応なし, 検出力80%, 両側5% → 各群約 `6,300` 問（`±5%`）。
  - 判定ゲーム12題（10/12 以上合格、確信度入力＋較正表示）。
- **ミニ Capstone (`AC-CAP-01..03`)**:
  - 報告スキーマ検証（loss 曲線、予測先行アブレーション1件、見積り vs 実測比較）。
  - 見積りと実測の乖離が 1.5 倍超のとき原因記述欄が必須（スキーマ検証）。
  - ⑤防衛5問にルーブリック項目別自己評価＋模範解答差分表示。

---

## 5. Verification Command Suite (Final Gate)

```bash
pnpm install --frozen-lockfile
python3 scripts/generate-reference.py --check
pnpm format:check
pnpm lint
pnpm typecheck
pnpm content:validate
pnpm curriculum:validate
pnpm test:unit
pnpm test:numerical
pnpm build
pnpm test:e2e
```

---

## 6. Codex `/goal` Launch Prompt Template

Codex で `/goal` を起動する際は、以下をそのまま渡して実行する：

```text
/goal /home/macha/workspace/llm-learning/DESIGN_SPEC.md を唯一の正本として読み込み、LLM-learning（Step 1: Milestone 1A および Step 2: Milestone 1B、GitHub Pages 配信対応）をグリーンフィールドから完全実装せよ。
1) まず Step 1（Milestone 1A: 基盤・デザインシステム・3ペインワークベンチ・DAG/記号台帳・純TS数値エンジン・Worker・隔離Pyodideランナー・IndexedDB/SRS・M3 Attention 垂直スライス）を完了し、Gate 1A の全コマンド（lint / typecheck / content:validate / curriculum:validate / test:unit / test:numerical / build / test:e2e + a11y）が終了コード0で通ることを確認して git commit する。
2) 次に Step 2（Milestone 1B: 残り7モジュール M1,M2,M4,M5,M6,M7,M8 + 専用ラボ7種 + scripts/generate-reference.py による実計算/実学習フィクスチャ + 診断テスト30問 + ミニCapstone）を完了し、AC-G-01〜13、AC-M1〜M8、AC-CAP-01〜03 をすべて自動テストで実証し、Section 5 の全検証コマンドが終了コード0で通過するまで反復修正して完了すること。
3) テスト改ざん・許容誤差の緩和・skip/.only・ダミー合成曲線・Em-dash(—)・Interフォント・絵文字UIアイコンは一切禁止する。
```
