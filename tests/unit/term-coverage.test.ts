import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { runValidator, withContentTree } from "../helpers/content-tree";

const SLOW = 240_000;
const REPO_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
  "..",
);

interface GlossaryTerm {
  id: string;
  ja: string;
  en: string;
  definedIn: string;
}

function m3Path(root: string): string {
  return path.join(root, "src", "content", "modules", "m3-attention.mdx");
}

function readTerms(root: string): GlossaryTerm[] {
  const file = path.join(root, "src", "content", "glossary", "terms.json");
  const parsed = JSON.parse(readFileSync(file, "utf8")) as {
    terms: GlossaryTerm[];
  };
  return parsed.terms;
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// frontmatter を除いた本文の開始位置
function bodyStart(raw: string): number {
  const m = /^---\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|$)/.exec(raw);
  return m ? m[0].length : 0;
}

interface FirstUse {
  parenStart: number;
  parenEnd: number;
  bilingual: boolean;
}

// 本文での ja の初出と、直後の括弧内に英語があるかどうか(装飾には依存しない)
function firstUse(raw: string, ja: string, en: RegExp): FirstUse | null {
  const at = raw.indexOf(ja, bodyStart(raw));
  if (at < 0) {
    return null;
  }
  const parenStart = at + ja.length;
  const m = /^\s*[（(][^）)\n]*[）)]/.exec(raw.slice(parenStart));
  const paren = m?.[0] ?? "";
  return {
    parenStart,
    parenEnd: parenStart + paren.length,
    bilingual: m !== null && en.test(paren),
  };
}

async function expectGreen(root: string): Promise<void> {
  const content = await runValidator("validate-content", root);
  expect(content.code, content.stderr).toBe(0);
  const dag = await runValidator("validate-dag", root);
  expect(dag.code, dag.stderr).toBe(0);
}

const M3_TERMS = [
  { label: "注意機構", ja: "注意機構", en: /attention/i },
  { label: "因果マスク", ja: "因果マスク", en: /causal\s+mask/i },
];

describe("AC-G-07 first use carries English (mutation)", () => {
  it.each(M3_TERMS)(
    "validate-content fails when the first English of $label is removed but later English remains",
    async ({ ja, en }) => {
      await withContentTree(async (root) => {
        const file = m3Path(root);
        const original = readFileSync(file, "utf8");

        const before = firstUse(original, ja, en);
        expect(before, `${ja} must appear in the M3 body`).not.toBeNull();
        expect(before?.bilingual, `${ja} first use needs English`).toBe(true);
        if (!before) {
          return;
        }

        const mutated =
          original.slice(0, before.parenStart) +
          original.slice(before.parenEnd);
        expect(mutated).not.toBe(original);
        expect(
          en.test(mutated.slice(before.parenStart)),
          `${ja} must still have English later in M3`,
        ).toBe(true);
        expect(firstUse(mutated, ja, en)?.bilingual).toBe(false);

        writeFileSync(file, mutated, "utf8");
        expect(readFileSync(file, "utf8")).toBe(mutated);
        const red = await runValidator("validate-content", root);
        expect(red.code).not.toBe(0);

        writeFileSync(file, original, "utf8");
        expect(readFileSync(file, "utf8")).toBe(original);
        await expectGreen(root);
      });
    },
    SLOW,
  );
});

describe("AC-G-02 term is defined in the module (mutation)", () => {
  it(
    "validate-dag fails when every 因果マスク is removed from M3, and is green after restore",
    async () => {
      await withContentTree(async (root) => {
        const file = m3Path(root);
        const original = readFileSync(file, "utf8");
        const term = "因果マスク";
        expect(original.includes(term), "M3 must use 因果マスク").toBe(true);

        const mutated = original.split(term).join("");
        expect(mutated).not.toBe(original);
        expect(mutated.includes(term)).toBe(false);

        writeFileSync(file, mutated, "utf8");
        expect(readFileSync(file, "utf8")).toBe(mutated);
        const red = await runValidator("validate-dag", root);
        expect(red.code).not.toBe(0);

        writeFileSync(file, original, "utf8");
        expect(readFileSync(file, "utf8")).toBe(original);
        await expectGreen(root);
      });
    },
    SLOW,
  );
});

describe("glossary and lesson agree on bilingual first use", () => {
  const CHECKED = [
    { label: "注意機構", ja: "注意機構", en: /attention/i },
    { label: "因果マスク", ja: "因果マスク", en: /causal\s+mask/i },
    { label: "standard deviation", ja: undefined, en: /standard\s+deviation/i },
    { label: "covariance", ja: undefined, en: /covariance/i },
    { label: "projection", ja: undefined, en: /projection/i },
    { label: "padding", ja: undefined, en: /padding/i },
    { label: "dropout", ja: undefined, en: /dropout/i },
  ];

  it.each(CHECKED)(
    "$label is defined in the glossary and first used with English in M3",
    ({ ja, en }) => {
      const terms = readTerms(REPO_ROOT);
      const candidates = terms.filter(
        (t) => en.test(t.en) && (ja === undefined || t.ja.includes(ja)),
      );
      expect(candidates.length, "glossary entry is missing").toBeGreaterThan(0);
      for (const t of candidates) {
        expect(t.ja.trim().length).toBeGreaterThan(0);
        expect(/[A-Za-z]/.test(t.en)).toBe(true);
        expect(t.definedIn).toBe("M3-ATTN");
      }

      const lesson = readFileSync(m3Path(REPO_ROOT), "utf8");
      const present = candidates.filter((t) => lesson.includes(t.ja));
      expect(present.length, "glossary term is absent from M3").toBeGreaterThan(
        0,
      );
      for (const t of present) {
        const use = firstUse(lesson, t.ja, new RegExp(escapeRegExp(t.en), "i"));
        expect(
          use?.bilingual,
          `first use of ${t.ja} needs ${t.en} in parentheses`,
        ).toBe(true);
      }
    },
  );
});
