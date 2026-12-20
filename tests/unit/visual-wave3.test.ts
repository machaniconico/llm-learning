import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { course } from "../../src/domain/curriculum/course";
import { diagramCatalog } from "../../src/content/diagrams/catalog";
import {
  chapterDiagrams,
  summaries,
} from "../../src/content/diagrams/summaries";
import { spotQuestions } from "../../src/content/diagrams/spot-the-bug";
import { reuseGraph, traceGraph } from "../../src/numerics/autograd";

it("covers all eight lessons with complete notes and their own catalog links", () => {
  expect(Object.keys(summaries)).toHaveLength(8);
  for (const { slug } of course) {
    const { formula, meaning, cost, bug, tradeoff } = summaries[slug];
    for (const line of [formula, meaning, cost, bug, tradeoff])
      expect(line.trim()).not.toBe("");
    expect(cost).toContain("O(");
    const links = chapterDiagrams(slug);
    expect(links).toHaveLength(3);
    for (const link of links)
      expect(diagramCatalog.find((d) => d.id === link.id)?.slug).toBe(slug);
  }
});
it("identifies one fault per diagram and guides every other choice", () => {
  expect(Object.keys(spotQuestions)).toEqual(["1", "3", "4", "6"]);
  for (const { spots, answer, explanation } of Object.values(spotQuestions)) {
    expect(new Set(spots.map((s) => s.id)).size).toBe(spots.length);
    expect(spots.filter((s) => s.id === answer)).toHaveLength(1);
    expect(explanation.length).toBeGreaterThan(20);
    for (const s of spots) if (s.id !== answer) expect(s.hint).toBeTruthy();
  }
});
it("checks the gradient, causal mass and redundant projections", () => {
  const grad = traceGraph(reuseGraph, [3]).grads[0];
  expect(grad).toBe(7);
  expect(spotQuestions[1].explanation).toContain("= " + grad);
  const weights = spotQuestions[3].spots;
  for (const row of [1, 2, 3])
    expect(
      weights
        .filter((s) => s.id.startsWith(row + "-"))
        .reduce((sum, s) => sum + Number(s.label), 0),
    ).toBeCloseTo(1);
  expect(
    weights
      .filter((s) => Number(s.id[2]) > Number(s.id[0]) && Number(s.label) > 0)
      .map((s) => s.id),
  ).toEqual([spotQuestions[3].answer]);
  expect(
    spotQuestions[6].spots
      .filter((s) => s.label === "計算" && s.id[0] !== s.id[2])
      .map((s) => s.id),
  ).toEqual([spotQuestions[6].answer]);
});
it("keeps the diagrams token-based and avoids decorative UI patterns", () => {
  for (const path of [
    "components/diagrams/ChapterSummary.tsx",
    "components/diagrams/primitives/SpotTheBug.tsx",
    "content/diagrams/summaries.ts",
    "content/diagrams/spot-the-bug.ts",
    "styles/diagrams.css",
  ]) {
    const src = readFileSync("src/" + path, "utf8");
    expect(src, path).not.toMatch(
      /\u2014|\bInter\b|\p{Emoji_Presentation}|\p{Extended_Pictographic}|#[a-f0-9]{3,8}\b|repeat\(\s*3\s*,|grid-cols-3/iu,
    );
    if (path.endsWith(".css"))
      expect(src).toMatch(/\.chapter-summary\s*\{[^}]*tabular-nums/);
  }
});
