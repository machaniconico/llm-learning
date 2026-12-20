import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { tensorRank } from "../../src/components/diagrams/overview/TensorRankGlyph";
import { confidenceCounts } from "../../src/components/diagrams/overview/DiagnosticProfile";
import { masteryMatrix } from "../../src/components/diagrams/overview/MasteryHeatmap";
import { pathFor } from "../../src/paths";
import { DAY_MS } from "../../src/domain/progress/mastery-fsm";
import { empty } from "../../src/stores/session";
import notation from "../../src/content/glossary/notation.json";
import extra from "../../src/content/glossary/notation-1b.json";

it("counts axes rather than factors in a dimension", () => {
  for (const s of [...notation.symbols, ...extra.symbols]) {
    expect(tensorRank(s.shape), s.id).toBe(
      s.id === "grad" ? null : ["Q", "K", "V", "W_O"].includes(s.id) ? 2 : 0,
    );
  }
  expect(
    ["()", "[T]", "(T, d)", "B × T × d", "[B, h, T, d_k]"].map(tensorRank),
  ).toEqual([0, 1, 2, 3, 4]);
});
it("partitions the full test and isolates missing ratings and confident errors", () => {
  expect(
    confidenceCounts(
      [
        { correct: true, confidence: "sure" },
        { correct: true, confidence: "unsure" },
        { correct: true },
        { correct: false, confidence: "sure" },
        { correct: false, confidence: "unsure" },
      ],
      30,
    ),
  ).toEqual({
    certain: 1,
    unsure: 1,
    unrated: 1,
    missed: 27,
    overconfident: 1,
  });
  expect(confidenceCounts([], 30).missed).toBe(30);
});
it("uses the ladder criteria and deployed lesson anchors for all 48 cells", () => {
  const matrix = masteryMatrix([
    {
      moduleId: "M1-AUTOGRAD",
      state: "in_progress",
      enteredAtMs: null,
      updatedAtMs: 1,
      ladder: {
        ...empty,
        quizScore: 0.8,
        implementPassRate: 0.99,
        deriveCompleted: true,
      },
    },
  ]);
  expect(matrix).toHaveLength(8);
  for (const { m, cells } of matrix) {
    expect(cells.map((c) => c.href)).toEqual(
      [
        "derive",
        "implement",
        "break",
        "estimate-defend",
        "estimate-defend",
        "estimate-defend",
      ].map((s) => pathFor("learn/" + m.slug) + "#stage-" + s),
    );
    expect(cells.filter((c) => c.done).map((c) => c.key)).toEqual(
      m.number === 1 ? ["derive", "quiz"] : [],
    );
  }
});
it("schedules the next test relative to the current state", () => {
  for (const state of ["passed", "retained", "mastered"] as const) {
    const [row] = masteryMatrix([
      {
        moduleId: "M1-AUTOGRAD",
        state,
        enteredAtMs: 10,
        updatedAtMs: 10,
        ladder: {
          ...empty,
          deriveCompleted: true,
          implementPassRate: 1,
          debugCorrectCount: 2,
          estimatePassed: true,
          defendWritten: true,
          quizScore: 1,
        },
      },
    ]);
    expect(row?.due).toBe(10 + (state === "passed" ? 7 : 30) * DAY_MS);
  }
});
it("uses theme tokens and accessible UI typography", () => {
  for (const file of [
    ...[
      "TensorRankGlyph",
      "DiagramGallery",
      "DiagnosticProfile",
      "MasteryHeatmap",
    ].map((n) => "components/diagrams/overview/" + n + ".tsx"),
    "components/Diagnostic.tsx",
    "components/Records.tsx",
    "pages/reference.astro",
    "styles/diagrams.css",
  ]) {
    const src = readFileSync("src/" + file, "utf8");
    expect(src, file).not.toMatch(
      /\u2014|\bInter\b|\p{Emoji_Presentation}|\p{Extended_Pictographic}|#[a-f0-9]{3,8}\b/iu,
    );
    if (file.endsWith(".css")) expect(src).toContain("tabular-nums");
  }
});
