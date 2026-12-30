# LLM 学習ワークベンチ

日本語で数式を追い、図と Python 実験で確かめる全 8 モジュールの静的アプリです。要件と受け入れ条件は [DESIGN_SPEC.md](DESIGN_SPEC.md) を唯一の仕様書とします。

## ローカルで動かす

Linux で Node.js 24、pnpm 11.13.1（package.json 指定）、Python 3.12 と venv を用意します。リポジトリのルートで次を実行します。

```bash
python3.12 -m venv "$HOME/.venvs/llm-learning"
source "$HOME/.venvs/llm-learning/bin/activate"
python3 -m pip install numpy==2.5.2
pnpm install --frozen-lockfile
pnpm exec playwright install --with-deps chromium firefox
pnpm dev
```

[開発画面](http://localhost:4321/llm-learning/) を開きます。ポートが変わった場合は起動ログの URL を使います。静的ファイルは `pnpm build` で `dist/` に生成し、`pnpm preview` で確認できます。

ランチャースクリプトからも起動できます。

```bash
./start-llm-learning.sh
./start-llm-learning.sh --with-studio
./start-llm-learning.sh --help
```

`--with-studio`（`--studio`）を付けると、Astro 学習サイトに加えて [Small LLM Studio](studio/README.md) も起動します（既定ポート 8765）。ポートは `--port` / `--studio-port`、ブラウザーの自動オープンは `--no-browser` で変更できます。Studio の準備と CLI の使い方は [studio/README.md](studio/README.md) を参照してください。

## 学習を始める

初回の「続きから」は M3 を開きます。M3 の基礎用語を他の単元でも使うため、前提知識として案内します。合格前でも各単元を受講できます。

診断は 30 問で、M2・M8 は 3 問中 2 問、ほかは各 4 問中 3 問が目安です。未回答を誤答として、M1 から順に目安に届かなかった最初の単元を勧めます。すべて達成するとミニ Capstone を勧めます。診断で習得状態は変わりません。進行中の単元があれば、再開時は最後に更新した単元を優先します。学習記録はブラウザー内に保存されます。

## モデル図鑑

[モデル図鑑](/llm-learning/models) は記号台帳のリンクから開けます。Ctrl+K（macOS では Cmd+K）で「モデル図鑑」を検索して開くこともできます。

手元で差分を確認するには `pnpm models:update --dry-run`、図鑑データを更新するには `pnpm models:update` を実行します。

GitHub Actions の `Update Models Catalog` は毎週月曜 06:00（日本時間）に実行されます。Actions 画面から手動でも実行でき、差分があれば専用ブランチの更新 PR を作成します。オープン中の更新 PR があれば、その PR を更新します。

## 検証

新しいシェルではテストの前に `source "$HOME/.venvs/llm-learning/bin/activate"` を実行してください。テスト内の数値検証は `python3 -B -P` を `PYTHON*` 環境変数を除外した隔離環境で実行し、ユーザー領域のパッケージや継承した Python 設定を読み込みません。開発サーバーなどが 4321 番を使用中なら、先に `export PLAYWRIGHT_PORT=4843` を設定します。

仕様書 §5 の順番で実行します。E2E はビルド済みの画面を Chromium と Firefox で確認します。

```bash
pnpm install --frozen-lockfile
python3 -B -P scripts/generate-reference.py --check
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

## GitHub Pages

公開する場合はリポジトリ設定の Pages で GitHub Actions を選び、Actions の Pages ワークフローを手動で起動します（`workflow_dispatch`）。検証に通ると `dist/` が配信されます。既定のベースパスは `/llm-learning/` です。
