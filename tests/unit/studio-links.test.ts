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
  "m8-eval-statistics": "training",
  capstone: "training",
} satisfies Record<(typeof course)[number]["slug"] | "capstone", string>;

describe("studioExperimentFor", () => {
  it.each([...course.map(({ slug }) => slug), "capstone"] as const)(
    "maps %s to a runnable Studio experiment",
    (slug) => {
      const { title, tab, description, command, launchCommand, url } =
        studioExperimentFor(slug);

      expect(title.trim()).not.toBe("");
      expect(tab.trim()).not.toBe("");
      expect(description.trim()).not.toBe("");
      expect(command).toMatch(/^cd studio && uv run (?:--extra hf )?llm \S/);
      expect(launchCommand).toMatch(
        /^cd studio && uv run (?:--extra hf )?llm studio$/,
      );
      expect(url).toBe(`http://127.0.0.1:8765/#${tabs[slug]}`);
    },
  );

  it.each([undefined, "unknown", "constructor", "__proto__"])(
    "falls back to the Studio launch guide for %s",
    (slug) => {
      expect(studioExperimentFor(slug)).toMatchObject({
        title: "Small LLM Studio",
        tab: "Training Monitor",
        command: "cd studio && uv run llm studio",
        url: "http://127.0.0.1:8765/",
      });
    },
  );
});
