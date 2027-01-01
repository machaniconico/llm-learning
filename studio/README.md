# Small LLM Studio

Python 3.12 以上と uv を使い、RTX 5090（32 GB、sm_120）向けの PyTorch cu128 環境をこのディレクトリに作ります。以降のコマンドはすべて `studio/` で実行します。

```bash
cd studio
uv sync --extra dev
uv run llm env
```

`cuda` が 12.8、`arch` が sm_120、`bf16` と `sdpa` が true なら GPU での順伝播と逆伝播に成功しています。CUDA が見えない場合は CPU で動作します。初回の環境構築と公開データ取得にはネットワークが必要です。

## 英語5分コース

まずは TinyStories の一部で試します。5分は目安で、ダウンロードや初回コンパイルの時間は環境によって変わります。

```bash
uv run llm data prepare tinystories-en --max-docs 5000
uv run llm tokenizer train --vocab-size 8192
uv run llm tokenizer inspect "Once upon a time"
uv run llm train pretrain --preset nano --max-steps 300
uv run llm generate "Once upon a time" --max-tokens 80 --top-p 0.9
uv run llm eval
```

`eval` は検証データから抽出した4バッチの loss、perplexity、生成速度を表示します。学習中は `runs/pretrain/metrics.jsonl` に更新ごとの loss、学習率、tok/s、GPU 使用バイト数を記録します。評価時には検証 loss と生成例も入ります。

## 日本語コース

**データを切り替える前に**、以前のモデルを後で使う場合は `data/` を丸ごと別の場所に保管してください。`tokenizer train` はトークナイザーと train・val バイナリを置き換えます。生成・再開・SFT には元のトークナイザーが必要です。

```bash
uv run llm data prepare wiki-ja --max-docs 3000 --max-bytes 50000000
uv run llm tokenizer train --vocab-size 16384
uv run llm tokenizer inspect "東京の歴史"
uv run llm train pretrain --preset micro --run-id ja --max-steps 1000 --grad-accum 2
uv run llm generate "日本の首都は" --run-id ja --temperature 0.8
uv run llm eval --run-id ja
```

日英を交互に読むには `bilingual-mix`、独自データには `uv run llm data prepare custom --source ./texts` を使います。UTF-8 の .txt と、各行が `{"text":"本文"}` の .jsonl に対応します。各 split にコンテキスト長 + 1 以上のトークンが必要です。

## 初心者向け事後学習キット

[0から構築](http://127.0.0.1:8765/#guide) の工程 4 で「教材を一括準備」を押します。ネット接続やモデルがなくても、SFT 36 件、DPO 24 件、GRPO 24 件を作成し、各教材の先頭 2 件を確認できます。既存の各 4 件のデモは別ファイルです。

事前学習後は SFT → DPO → GRPO の順に設定し、各回 Training Monitor で「学習を開始」を押します。LoRA を選んだ場合は学習後に工程 4 の「LoRA をマージする」から `kit-sft` 系の Run に保存します。比較用の質問を選び、対話画面で送信すると、同じ質問への学習前後の回答が並びます。短いコースの目的は学習と計測の体験で、回答の改善は保証されません。

CLI では次の手順で試せます。学習例は `pretrain/latest` がある場合です。

```bash
uv run llm kit status
uv run llm kit prepare
uv run llm train sft --dataset data/sft-kit.jsonl --run-id kit-sft --batch-size 2
uv run llm train dpo --dataset data/dpo-kit.jsonl --source kit-sft --reference kit-sft --run-id kit-dpo --batch-size 2
uv run llm train grpo --dataset data/grpo-kit.jsonl --source kit-dpo --reference kit-dpo --run-id kit-grpo --batch-size 1 --max-steps 30 --max-new-tokens 12
```

`kit prepare` は有効な教材を残し、不足分だけ作成します。破損時は編集内容を退避してから `uv run llm kit prepare --force` で **3 ファイルすべて** を再生成してください。

## SFT と対話

英語コースの直後は次の手順で動作を確認できます。日本語コースの直後は `--source ja` を指定します。デモは日英4件で、応答品質の評価には追加データが必要です。

```bash
uv run llm data prepare sft-demo
uv run llm train sft --source pretrain --run-id sft --max-steps 50
uv run llm chat --run-id sft
```

各質問は独立しています。`/exit` で終了します。独自データは `--dataset data/dialogue.jsonl` で指定し、次の形式で1行に1会話を書きます。

```json
{"messages":[{"role":"system","content":"短く答えてください。"},{"role":"user","content":"富士山の高さは？"},{"role":"assistant","content":"3776メートルです。"}]}
```

assistant 本文とその直後の EOS を予測対象にします。切り詰め後に教師が残らない行は除きます。有効な会話の先頭約1割を検証用に取り分け、1件だけの場合は学習と検証で共用します。

## LoRA → DPO → GRPO

`pretrain` とそのトークナイザーから始めます。LoRA は差分を `runs/sft-lora/adapter.pt` に保存します。元のモデルを残したまま、新しい Run にマージしてから生成や次の学習に使います。

```bash
uv run llm data prepare sft-demo
uv run llm train sft --source pretrain --source-which latest --run-id sft-lora --lora --lora-rank 8 --lora-alpha 16 --lora-dropout 0
uv run llm lora merge --adapter-run sft-lora --run-id sft-merged
uv run llm data prepare dpo-demo
uv run llm train dpo --source sft-merged --run-id dpo --dataset data/dpo-demo.jsonl --beta 0.1
uv run llm data prepare grpo-demo
uv run llm train grpo --source dpo --source-which best --run-id grpo --dataset data/grpo-demo.jsonl --group-size 4 --max-new-tokens 32
uv run llm chat --run-id grpo
```

DPO は `prompt`・`chosen`・`rejected`、GRPO は `prompt`・`answer` を文字列で持つ JSONL を使います。どちらも参照モデルは初期モデルと同じです。別のモデルを固定するには `--reference sft --reference-which best` を追加します。GRPO では正解との完全一致を報酬とし、検証報酬が最大のモデルを `best.pt` に保存します。マージ済み Run は `--source` に使えますが、`--resume` はできません。

## HF LoRA SFT

自作モデルの事前学習は不要です。チャットテンプレート付きトークナイザー、設定、safetensors 重みを含むローカルスナップショットを次のパスに配置します。生成時にも同じベースが必要です。

```bash
uv sync --extra hf
uv run llm data prepare sft-demo
uv run --extra hf llm train hf-sft --model data/hf-models/qwen2.5-0.5b-instruct --run-id hf-sft --dataset data/sft-demo.jsonl
uv run --extra hf llm hf-generate "日本の首都は？" --run-id hf-sft --max-tokens 32
uv run --extra hf llm studio
```

HF SFT は完了時または更新後の正常停止時に `runs/hf-sft/adapter/` を公開します。再開には対応していません。DPO・GRPO・HF SFT は学習と検証を分けるため、有効なデータが最低2行必要です。

## 保存・再開

通常の事前学習・SFT・DPO では評価間隔（既定50更新）と最終更新で `runs/<run_id>/latest.pt`、検証 loss 改善時に `best.pt` を保存します。再開は同じデータ・設定で元のコマンドに `--resume` を追加します。

```bash
uv run llm train pretrain --preset nano --max-steps 300 --resume
```

`--max-steps` は累計更新数です。上限を延長しても保存済みの学習率スケジュールを維持します。再開時に保存位置より先のログを切り戻します。別の実験には新しい `--run-id` を指定してください。任意で `--compile` を使えます。

## Web UI

```bash
uv run llm studio
```

[Training Monitor](http://127.0.0.1:8765/) で学習方式を選び、指標を確認できます。SFT のマージ欄で保存したモデルと公開済み HF アダプターは Chat & Playground で選べます。HF では Top-10 を表示しません。[API ドキュメント](http://127.0.0.1:8765/docs) で入出力を確認できます。サーバーはローカルの単一プロセスで使います。学習・マージ・生成は同時に1件までで、CLI からの別プロセスは排他の対象外です。

- `POST /api/jobs/{kind}`（`pretrain`、`sft`、`dpo`、`grpo`、`hf-sft`）が返す job_id を使い、`GET /api/jobs/{job_id}` で状態確認、`POST /api/jobs/{job_id}/stop` で停止します。
- `GET /api/runs/{run_id}/stream` はログ先頭から metric イベントを配信します。Training Monitor では複数 Run の Loss 比較グラフと Markdown / JSON 比較レポート出力、`GET /api/lora/adapters/summary` による LoRA アダプター比較が使えます。
- **Model Radar** タブ（`GET /api/models/radar`、`POST /api/models/radar/download`、`GET /api/models/radar/downloads/{job_id}`）で Hugging Face Hub の小型モデルを検索・取得し、そのまま HF LoRA SFT のベースモデルに設定できます。
- **Chat & Playground** では `POST /api/generate/stream` に `{"run_id":"sft","which":"best","chat":true,"prompt":"こんにちは"}` を渡すと候補確率付きの token イベントと終了時の done が届きます。ローカルで Ollama が起動していれば `GET /api/ollama/status` / `POST /api/ollama/generate` で直接比較できます。

## プリセット

語彙数 8,192、入出力の重み共有ありでの概算です。実際の語彙数により変わります。

| 名前 | パラメータ数 | 幅 | 層 | Q / KV ヘッド | コンテキスト | 用途 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| nano | 12.6M | 384 | 6 | 6 / 2 | 512 | 動作確認 |
| micro | 26.7M | 512 | 8 | 8 / 2 | 1024 | 日英入門 |
| small | 81.8M | 768 | 12 | 12 / 4 | 1024 | 中規模実験 |
| medium | 274.3M | 1024 | 24 | 16 / 4 | 2048 | 長文実験 |

`env` の学習用メモリ見積もりは重み・勾配・Adam の状態を含みます。活性値や一時領域は別途必要です。メモリが不足する場合は `--batch-size` を下げて `--grad-accum` を増やします。

## テスト

```bash
HF_HUB_OFFLINE=1 uv run --extra dev --extra hf pytest -q
node --check src/small_llm/web/app.js
node tests/posttrain_logic.cjs
uv run --extra dev ruff check src tests
```

テストはローカルの小規模データを使います。画面ロジックのテストには Node.js が必要です。リポジトリの Playwright と Chromium を導入済みなら、`node tests/posttrain_ui.cjs` でモック API を使った画面操作も確認できます。CUDA が見えない場合は GPU スモークだけをスキップします。

## 量子化・エクスポート

Model Inspector の「量子化・エクスポート」でフルモデルの Run と latest / best を選びます。LoRA は先にマージしてください。学習時と同じ `data/tokenizer.json` が必要です。書き出しは CPU で行い、Web 版では学習・生成と同時に実行できません。

```bash
uv run llm export --run-id pretrain --which latest --format gguf --precision q4_0 --export-name story-q4
uv run llm export --run-id pretrain --which latest --format gguf --precision q8_0 --export-name story-q8
uv run llm export --run-id pretrain --which best --format hf --precision f16 --export-name story-hf
uv run llm export --run-id pretrain --format checkpoint --precision int8 --export-name story-int8
```

| 形式 | 精度 | 主なファイル |
| --- | --- | --- |
| GGUF v3 | f32 / f16 / q8_0 / q4_0 | model.gguf（Q8_0・Q4_0 は行幅が 32 の倍数のときのみ） |
| Hugging Face Llama | f32 / f16 / bf16 | model.safetensors、設定、トークナイザー |
| Studio | int8 | model.int8.pt、tokenizer.json |

出力名は半角英数字と `_`、`-` の 1〜80 文字です。`exports/<出力名>/` に保存し、同名の出力は上書きしません。`POST /api/export` に CLI と同じ項目（キーは `run_id`、`which`、`format`、`precision`、`export_name`）を JSON で渡すと、CLI の標準出力と同じ `manifest.json` の内容を返します。`GET /api/exports` で新しい順に一覧でき、GGUF 出力は `GET /api/exports/{export_name}/ollama`（および Web UI の Ollama ガイド）で `Modelfile` と `ollama create` / `ollama run` / `ollama show` 手順を確認できます。

削減率は共有重みを一度だけ数えた FP32 と、スケールを含む変換後の重みを比較します。実ファイルサイズは manifest を除く合計です。復元した重みのコサイン類似度は 1 に近く、最大絶対誤差は 0 に近いほど元の重みに忠実です。生成品質は別途確認してください。

Studio INT8 は保存用です。読み込むと FP32 に戻るため、推論時には FP32 分のメモリが必要です。

```python
from pathlib import Path
from small_llm.export import load_int8_checkpoint
from small_llm.tokenizer import load_tokenizer

folder = Path("exports/story-int8")
tok = load_tokenizer(folder / "tokenizer.json")
model = load_int8_checkpoint(folder / "model.int8.pt", tok, "cpu")
```

### 推論ベンチマーク・FP32 比較

Model Inspector の「量子化・エクスポート」で比較対象を選び、プロンプトと最大トークン数を入力して「CPU で比較する」を押します。生成文の下でトークン ID を展開できます。元の latest / best が更新されたら、新しい出力名で書き出し直してください。

```bash
uv run llm benchmark-export --export-name story-int8 --prompt "Hello" --max-tokens 32
uv run --extra hf llm benchmark-export --export-name story-hf --prompt "こんにちは" --chat
```

`POST /api/export/benchmark` に `{"export_name":"story-int8","prompt":"Hello","max_tokens":32,"chat":false}` を送ると、CLI と同じ JSON が返ります。`max_tokens` は 1〜128（既定 32）、`chat` は既定で無効です。入力と生成上限の合計をモデルのコンテキスト長以内にしてください。

元の FP32 と書き出したモデルを CPU で順に読み込み、同じ入力で greedy 生成します。読み込み時間、生成速度、EOS を含む生成 ID の一致率と、書き出し時の重みのサイズ比・コサイン類似度を確認できます。INT8 は FP32 に展開します。HF はサーバー起動時にも `--extra hf` が必要です。GGUF は llama.cpp で実行してください。
