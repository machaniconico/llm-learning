import type { course } from "./course";

type StudioSlug = (typeof course)[number]["slug"] | "capstone";

const studioTabs = {
  guide: "0から構築ガイド",
  training: "Training Monitor",
  tokenizer: "Tokenizer Lab",
  inspector: "Model Inspector",
  chat: "Chat & Playground",
  radar: "最新モデル・レーダー",
} as const;

export const STUDIO_START_COMMAND = "cd studio && uv run llm studio";
const studioUrl = "http://127.0.0.1:8765/";

type StudioTab = keyof typeof studioTabs;
type RelatedTab = { tabId: StudioTab; label: string };

const japaneseGuide = {
  tabId: "guide",
  label: "日本語ゼロからコースを開く",
} as const satisfies RelatedTab;

type Experiment = {
  tabId: StudioTab;
  tabLabel?: string;
  title: string;
  description: string;
  command: `cd studio && uv run ${string}`;
  startsStudio?: true;
  highlights?: readonly string[];
  relatedTabs?: readonly RelatedTab[];
};

const experiments = {
  "m1-autograd": {
    tabId: "training",
    title: "逆伝播が動く環境を確かめる",
    description:
      "env で GPU の順伝播・逆伝播が動くか確認します。Training Monitor で事前学習の Run を選び、勾配から重みを更新するときの学習率の推移を見てみましょう。",
    command: "cd studio && uv run llm env",
  },
  "m2-bpe": {
    tabId: "tokenizer",
    title: "BPE のマージを一手ずつ追う",
    description:
      "英語で試すときは、初回に studio/ で uv run llm data prepare tinystories-en を実行します。日本語ゼロからコースでは wiki-ja または「日本語お試し」で日本語 BPE を試せます。語彙を学習したら、Tokenizer Lab でトークン境界とマージの順序を確かめます。",
    command: "cd studio && uv run llm tokenizer train --vocab-size 8192",
    highlights: ["日本語 BPE", "wiki-ja", "日本語お試し"],
    relatedTabs: [japaneseGuide],
  },
  "m3-attention": {
    tabId: "inspector",
    startsStudio: true,
    title: "因果 Attention をヒートマップで読む",
    description:
      "Model Inspector の構造図で GQA と RoPE を確認します。事前学習済みのチェックポイント（M4 または M5 で作成）を選ぶと、入力文の未来の位置がマスクされる様子をヒートマップで確認できます。",
    command: STUDIO_START_COMMAND,
  },
  "m4-transformer-gpt": {
    tabId: "inspector",
    title: "GPT の構造とパラメータ数を照合する",
    description:
      "Model Inspector で Transformer の構造図にある 7 種類の構成要素をたどります。M2 の学習データで nano を 200 ステップ学習し、保存された m4-nano のパラメータ数と推定 VRAM を確認しましょう。",
    command:
      "cd studio && uv run llm train pretrain --preset nano --max-steps 200 --run-id m4-nano",
  },
  "m5-training-bugzoo": {
    tabId: "training",
    title: "事前学習のログを読む",
    description:
      "M2 の学習データで nano を 300 ステップ学習します。Training Monitor で pretrain を選び、Loss、学習率、Tokens/s、VRAM の推移を追います。",
    command:
      "cd studio && uv run llm train pretrain --preset nano --max-steps 300",
  },
  "m6-sampling-kvcache": {
    tabId: "chat",
    title: "サンプリング条件と生成結果を比べる",
    description:
      "M5 の pretrain で生成を試し、Chat & Playground で Temperature・Top-K・Top-P を変えます。比較モードでは、元の FP32 を Before に、書き出し済みの INT8 または HF Llama モデルを After に選び、同じプロンプトで生成結果を見比べます。",
    command:
      'cd studio && uv run llm generate "Once upon a time" --run-id pretrain',
    highlights: ["Before / After", "INT8 / HF Llama", "FP32 比較"],
    relatedTabs: [{ tabId: "inspector", label: "Model Inspector を開く" }],
  },
  "m7-scaling-estimation": {
    tabId: "inspector",
    tabLabel: "Model Inspector / Pretrain",
    title: "モデルの規模と学習予算を比べる",
    description:
      "プリセット比較で nano から medium までの推定 VRAM を見比べ、パラメータ数から計算量を見積もります。量子化・エクスポート機能で INT8・HF・GGUF（Q4_0 を含む）に書き出し、ファイルサイズと CPU 推論ベンチマークの速度を比べます。LoRA を学習する場合は、M5 の pretrain と、studio/ で uv run llm data prepare sft-demo を実行して用意したデータを使い、LoRA アダプタの比較とマージから Q4_0 へ書き出す流れも確かめます。Ollama Modelfile ガイドに従ってローカルテスト推論も試せます。",
    command:
      "cd studio && uv run llm train sft --source pretrain --run-id sft-lora --lora",
    highlights: [
      "INT8 / HF / GGUF（Q4_0 含む）",
      "LoRA アダプタ比較とマージ → Q4_0",
      "CPU 推論ベンチマーク",
      "Ollama Modelfile とローカルテスト推論",
    ],
    relatedTabs: [{ tabId: "chat", label: "FP32 比較を開く" }],
  },
  "m8-eval-statistics": {
    tabId: "inspector",
    tabLabel: "Model Inspector / 定量評価",
    title: "定量評価パネルでモデルの性能を測る",
    description:
      "studio/ で uv run llm kit prepare を実行し、初心者向け事後学習キットで SFT・DPO・GRPO を試します。実験コマンドで pretrain の best チェックポイントの Perplexity を測ります。定量評価パネルでは Perplexity に加え、事後学習の DPO 勝率と GRPO 算数正答率を確認できます。Training Monitor の実験ラン比較レポート（Markdown / JSON 出力）を使えば、定量評価の結果と合わせて実験の記録を残せます。",
    command: "cd studio && uv run llm eval --run-id pretrain --which best",
    highlights: [
      "Perplexity",
      "DPO 勝率",
      "GRPO 算数正答率",
      "実験ラン比較レポート（Markdown / JSON）",
    ],
    relatedTabs: [
      { tabId: "training", label: "事後学習を開く" },
      japaneseGuide,
    ],
  },
  capstone: {
    tabId: "guide",
    startsStudio: true,
    title: "Small LLM Studio フルコース",
    description:
      "0から構築ガイドの日本語ゼロからコースで事前学習を行い、初心者向け事後学習キットで SFT/LoRA → DPO → GRPO と進みます。モデル図鑑（/models）で軽量 HF モデルを探し、Model Radar でワンクリックで取得できます。取得したモデルは data/hf-models/ に保存され、HF LoRA SFT のベースモデルとして使えます。Studio で学習した runs/ 内のチェックポイント（LoRA のマージ済みチェックポイントを含む）は GGUF Q4_0 に量子化し、Ollama の Modelfile ガイドに沿ってローカルテスト推論を試せます。量子化・エクスポート機能で INT8・HF・GGUF に書き出し、定量評価と元の FP32 との生成比較、Training Monitor の実験ラン比較レポート（Markdown / JSON）で得た実測値を課題の報告に使います。",
    command: "cd studio && uv run --extra hf llm studio",
    highlights: [
      "日本語ゼロからコース",
      "SFT/LoRA → DPO → GRPO",
      "モデル図鑑 / Model Radar でワンクリック取得",
      "GGUF Q4_0 と Ollama ローカルテスト推論",
      "INT8 / HF / GGUF",
      "定量評価",
      "FP32 比較",
      "実験ラン比較レポート（Markdown / JSON）",
    ],
    relatedTabs: [
      { tabId: "training", label: "事後学習を開く" },
      { tabId: "inspector", label: "定量評価を開く" },
      { tabId: "chat", label: "FP32 比較を開く" },
      { tabId: "radar", label: "最新モデル・レーダーを開く" },
    ],
  },
} satisfies Record<StudioSlug, Experiment>;

const fallback = {
  tab: studioTabs.training,
  title: "Small LLM Studio",
  description:
    "自分の PC でトークン化・学習・生成を試せる実験環境です。初めて使うときは、0から構築ガイドの日本語ゼロからコースから始められます。各章の末尾には、対応する実験とコマンドがあります。",
  command: STUDIO_START_COMMAND,
  launchCommand: STUDIO_START_COMMAND,
  url: studioUrl,
  highlights: undefined,
  relatedTabs: [japaneseGuide],
} as const;

function tabUrl(tabId: StudioTab) {
  return `${studioUrl}#${tabId}`;
}

export const STUDIO_RADAR_URL = tabUrl("radar");

export function studioExperimentFor(slug?: string) {
  const experiment: Experiment | undefined =
    slug && Object.hasOwn(experiments, slug)
      ? experiments[slug as StudioSlug]
      : undefined;

  const result = experiment
    ? {
        title: experiment.title,
        description: experiment.description,
        command: experiment.command,
        tab: experiment.tabLabel ?? studioTabs[experiment.tabId],
        url: tabUrl(experiment.tabId),
        launchCommand: experiment.startsStudio
          ? experiment.command
          : STUDIO_START_COMMAND,
        highlights: experiment.highlights,
        relatedTabs: experiment.relatedTabs,
      }
    : fallback;
  const { relatedTabs, ...details } = result;
  return {
    ...details,
    relatedTabs: relatedTabs?.map((tab) => ({
      ...tab,
      url: tabUrl(tab.tabId),
    })),
  };
}
