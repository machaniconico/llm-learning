import { describe, expect, it } from "vitest";
import { resolveRunnerUrl } from "../../src/runtime/python-client";

describe("runner URL resolution under a base path", () => {
  it.each([
    ["/llm-learning/", "/llm-learning/runner/index.html"],
    ["/llm-learning", "/llm-learning/runner/index.html"],
    ["/", "/runner/index.html"],
    ["/custom/deep/", "/custom/deep/runner/index.html"],
  ])("resolves %s to %s", (base, expected) => {
    expect(resolveRunnerUrl(base)).toBe(expected);
  });

  it("never produces a double slash", () => {
    for (const base of ["/", "/a", "/a/", "/a/b"]) {
      expect(resolveRunnerUrl(base)).not.toMatch(/\/\//);
    }
  });
});
