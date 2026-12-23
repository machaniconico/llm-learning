import type { course } from "./course";

type StudioSlug = (typeof course)[number]["slug"] | "capstone";

const studioTabs = {
  training: "Training Monitor",
  tokenizer: "Tokenizer Lab",
  inspector: "Model Inspector",
  chat: "Chat & Playground",
} as const;

export const STUDIO_START_COMMAND = "cd studio && uv run llm studio";
const studioUrl = "http://127.0.0.1:8765/";

type Experiment = {
  tabId: keyof typeof studioTabs;
  tabLabel?: string;
  title: string;
  description: string;
  command: `cd studio && uv run ${string}`;
  startsStudio?: true;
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
      "初回は studio/ で uv run llm data prepare tinystories-en を実行します。語彙を学習したら、Tokenizer Lab でサンプル文のトークン境界とマージの順序を確かめます。",
    command: "cd studio && uv run llm tokenizer train --vocab-size 8192",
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
      "M5 の pretrain で生成を試し、Chat & Playground で Temperature・Top-K・Top-P を変えます。比較モードでは、同じプロンプトの Before / After を並べて読めます。",
    command:
      'cd studio && uv run llm generate "Once upon a time" --run-id pretrain',
  },
  "m7-scaling-estimation": {
    tabId: "inspector",
    tabLabel: "Model Inspector / Pretrain",
    title: "モデルの規模と学習予算を比べる",
    description:
      "プリセット比較で nano から medium までの推定 VRAM を見比べ、パラメータ数から計算量を見積もります。M5 の pretrain と、studio/ で uv run llm data prepare sft-demo を実行して用意したデータで LoRA を学習します。",
    command:
      "cd studio && uv run llm train sft --source pretrain --run-id sft-lora --lora",
  },
  "m8-eval-statistics": {
    tabId: "training",
    title: "DPO の選好精度と GRPO の報酬を読む",
    description:
      "Training Monitor の SFT 設定で M7 の sft-lora を sft-merged にマージし、studio/ で uv run llm data prepare dpo-demo を実行します。DPO の選好精度と、GRPO で正解と完全一致したときの報酬を確認しましょう。",
    command:
      "cd studio && uv run llm train dpo --source sft-merged --run-id dpo",
  },
  capstone: {
    tabId: "training",
    startsStudio: true,
    title: "Small LLM Studio フルコース",
    description:
      "Training Monitor で事前学習、LoRA SFT とマージ、DPO、GRPO を順に試し、実測値を課題の報告に使います。HF LoRA SFT を試す場合は、ローカルに HF モデルも用意します。",
    command: "cd studio && uv run --extra hf llm studio",
  },
} satisfies Record<StudioSlug, Experiment>;

const fallback = {
  tab: studioTabs.training,
  title: "Small LLM Studio",
  description:
    "自分の PC でトークン化・学習・生成を試せる実験環境です。各章の末尾には、対応する実験とコマンドがあります。",
  command: STUDIO_START_COMMAND,
  launchCommand: STUDIO_START_COMMAND,
  url: studioUrl,
};

export function studioExperimentFor(slug?: string) {
  if (!slug || !Object.hasOwn(experiments, slug)) return fallback;

  const { tabId, tabLabel, startsStudio, ...experiment }: Experiment =
    experiments[slug as StudioSlug];
  return {
    ...experiment,
    tab: tabLabel ?? studioTabs[tabId],
    url: `${studioUrl}#${tabId}`,
    launchCommand: startsStudio ? experiment.command : STUDIO_START_COMMAND,
  };
}
