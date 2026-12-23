import { describe, expect, it } from "vitest";
import { terms } from "../../src/content/glossary/terms.json";
import { symbols } from "../../src/content/glossary/notation-1b.json";
import {
  matchesGlossary,
  normalizeQuery,
} from "../../src/domain/curriculum/glossary-search";

const gqa = terms.find((term) => term.id === "gqa")!;
const learningRate = symbols.find((symbol) => symbol.id === "eta")!;

describe("normalizeQuery", () => {
  it("normalizes full-width letters, digits, and spaces", () => {
    expect(normalizeQuery("　ＧＱＡ　　１２\tAttention\n")).toBe(
      "gqa 12 attention",
    );
  });
});

describe("matchesGlossary", () => {
  it("matches Japanese names, English names, and aliases regardless of case or width", () => {
    expect(matchesGlossary(gqa, "グループ化問合せ注意")).toBe(true);
    expect(matchesGlossary(gqa, "GROUPED-QUERY")).toBe(true);
    expect(matchesGlossary(gqa, "ｇＱａ")).toBe(true);
  });

  it("requires every word and matches across fields in any order", () => {
    expect(matchesGlossary(gqa, "Attention　 GQA  組")).toBe(true);
    expect(matchesGlossary(gqa, "GQA　行列積")).toBe(false);
  });

  it("searches notation IDs, LaTeX, shape, and definition", () => {
    expect(matchesGlossary(learningRate, "ＥＴＡ \\ETA  正の実数 重み")).toBe(
      true,
    );
  });

  it("matches empty and whitespace-only queries", () => {
    expect(matchesGlossary(gqa, "")).toBe(true);
    expect(matchesGlossary(learningRate, "　 \t\n ")).toBe(true);
  });

  it("returns false for an unrelated query", () => {
    expect(matchesGlossary(gqa, "存在しない語")).toBe(false);
  });
});
