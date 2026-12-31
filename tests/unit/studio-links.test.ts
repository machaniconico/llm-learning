import { describe, expect, it } from "vitest";
import { course } from "../../src/domain/curriculum/course";
import { studioExperimentFor } from "../../src/domain/curriculum/studio-links";

const tabs = {
  "m1-autograd": "training",
  "m2-bpe": "tokenizer",
  "m3-attention": "inspector",
  "m4-transformer-gpt": "inspector",
  "m5-training-bugzoo": "training",
  "m6-sampling-kvcache": "chat",
  "m7-scaling-estimation": "inspector",
  "m8-eval-statistics": "inspector",
  capstone: "guide",
} satisfies Record<(typeof course)[number]["slug"] | "capstone", string>;

describe("studioExperimentFor", () => {
  it.each([...course.map(({ slug }) => slug), "capstone"] as const)(
    "maps %s to a runnable Studio experiment",
    (slug) => {
      const {
        title,
        tab,
        description,
        command,
        launchCommand,
        url,
        relatedTabs,
      } = studioExperimentFor(slug);

      expect(title.trim()).not.toBe("");
      expect(tab.trim()).not.toBe("");
      expect(description.trim()).not.toBe("");
      expect(command).toMatch(/^cd studio && uv run (?:--extra hf )?llm \S/);
      expect(launchCommand).toMatch(
        /^cd studio && uv run (?:--extra hf )?llm studio$/,
      );
      expect(url).toBe(`http://127.0.0.1:8765/#${tabs[slug]}`);
      for (const related of relatedTabs ?? []) {
        expect(related.tabId).not.toBe(tabs[slug]);
        expect(related.label.trim()).not.toBe("");
        expect(related.url).toBe(`http://127.0.0.1:8765/#${related.tabId}`);
      }
    },
  );

  it.each([
    ["m2-bpe", ["日本語 BPE", "wiki-ja", "日本語お試し"], "guide"],
    [
      "m6-sampling-kvcache",
      ["Before / After", "INT8 / HF Llama", "FP32 比較"],
      "inspector",
    ],
    [
      "m7-scaling-estimation",
      [
        "INT8 / HF / GGUF（Q4_0 含む）",
        "LoRA アダプタ比較とマージ → Q4_0",
        "CPU 推論ベンチマーク",
        "Ollama Modelfile とローカルテスト推論",
      ],
      "chat",
    ],
  ] as const)(
    "highlights the new features for %s",
    (slug, highlights, tabId) => {
      const experiment = studioExperimentFor(slug);
      expect(experiment.highlights).toEqual(highlights);
      expect(experiment.relatedTabs).toMatchObject([{ tabId }]);
    },
  );

  it("opens quantitative evaluation from M8 and provides its command", () => {
    const experiment = studioExperimentFor("m8-eval-statistics");
    expect(experiment).toMatchObject({
      tab: "Model Inspector / 定量評価",
      url: "http://127.0.0.1:8765/#inspector",
      command: "cd studio && uv run llm eval --run-id pretrain --which best",
      launchCommand: "cd studio && uv run llm studio",
      highlights: [
        "Perplexity",
        "DPO 勝率",
        "GRPO 算数正答率",
        "実験ラン比較レポート（Markdown / JSON）",
      ],
      relatedTabs: [{ tabId: "training" }, { tabId: "guide" }],
    });
    expect(experiment.description).toContain("uv run llm kit prepare");
    expect(experiment.description).toContain("実験ラン比較レポート");
  });

  it("starts the capstone from the build guide with links to later steps", () => {
    expect(studioExperimentFor("capstone")).toMatchObject({
      tab: "0から構築ガイド",
      url: "http://127.0.0.1:8765/#guide",
      command: "cd studio && uv run --extra hf llm studio",
      launchCommand: "cd studio && uv run --extra hf llm studio",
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
        { tabId: "training" },
        { tabId: "inspector" },
        { tabId: "chat" },
        {
          tabId: "radar",
          label: "最新モデル・レーダーを開く",
          url: "http://127.0.0.1:8765/#radar",
        },
      ],
    });
  });

  it.each([undefined, "unknown", "constructor", "__proto__"])(
    "falls back to the Studio launch guide for %s",
    (slug) => {
      expect(studioExperimentFor(slug)).toMatchObject({
        title: "Small LLM Studio",
        tab: "Training Monitor",
        command: "cd studio && uv run llm studio",
        url: "http://127.0.0.1:8765/",
        relatedTabs: [
          {
            tabId: "guide",
            label: "日本語ゼロからコースを開く",
            url: "http://127.0.0.1:8765/#guide",
          },
        ],
      });
    },
  );
});
