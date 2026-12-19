import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import matter from "gray-matter";
import { describe, expect, it } from "vitest";
import { moduleManifestSchema } from "../../src/domain/curriculum/manifest";
import { readRootJson, readRootText } from "../helpers/files";
import { rootPath } from "../helpers/paths";

const validManifest = {
  id: "M3-ATTN",
  slug: "m3-attention",
  revision: 1,
  phase: 2,
  title: "注意機構",
  titleEn: "Attention",
  tracks: ["common"],
  prerequisites: [],
  objectives: [
    { id: "o1", description: "d1", competency: "C1" },
    { id: "o2", description: "d2", competency: "C2" },
    { id: "o3", description: "d3", competency: "C3" },
  ],
  ladder: {
    derive: { itemIds: ["d1"] },
    implement: { exerciseId: "m3-attention" },
    debug: { caseIds: ["b1"], predictionRequired: true },
    estimate: { drillIds: ["e1"], toleranceLog10: 0.18 },
    defend: { promptIds: ["f1"] },
  },
  labIds: ["attention-rope"],
  sources: [
    { ref: "Vaswani et al. 2017", pointer: "§3.2.1, Eq.1" },
    { ref: "Su et al. 2021", pointer: "§3.4.2" },
  ],
  timeBudgetMin: 120,
  tier: "A",
};

function mutated(patch: (m: Record<string, unknown>) => void) {
  const copy = structuredClone(validManifest) as Record<string, unknown>;
  patch(copy);
  return moduleManifestSchema.safeParse(copy).success;
}

describe("AC-G-01 manifest schema", () => {
  it("accepts a complete manifest", () => {
    expect(moduleManifestSchema.safeParse(validManifest).success).toBe(true);
  });

  it("defaults the estimate tolerance to 0.18", () => {
    const copy = structuredClone(validManifest) as Record<string, unknown>;
    const ladder = copy.ladder as Record<string, Record<string, unknown>>;
    delete ladder.estimate?.toleranceLog10;
    const parsed = moduleManifestSchema.parse(copy);
    expect(parsed.ladder.estimate.toleranceLog10).toBe(0.18);
  });

  it.each([
    ["fewer than three objectives", (m: Record<string, unknown>) => {
      m.objectives = (m.objectives as unknown[]).slice(0, 2);
    }],
    ["fewer than two sources", (m: Record<string, unknown>) => {
      m.sources = (m.sources as unknown[]).slice(0, 1);
    }],
    ["no tracks", (m: Record<string, unknown>) => {
      m.tracks = [];
    }],
    ["unknown track", (m: Record<string, unknown>) => {
      m.tracks = ["nonsense"];
    }],
    ["phase above 6", (m: Record<string, unknown>) => {
      m.phase = 7;
    }],
    ["revision zero", (m: Record<string, unknown>) => {
      m.revision = 0;
    }],
    ["unknown competency", (m: Record<string, unknown>) => {
      const first = (m.objectives as { competency: string }[])[0];
      if (first) {
        first.competency = "C9";
      }
    }],
    ["missing derive stage", (m: Record<string, unknown>) => {
      delete (m.ladder as Record<string, unknown>).derive;
    }],
    ["missing implement stage", (m: Record<string, unknown>) => {
      delete (m.ladder as Record<string, unknown>).implement;
    }],
    ["missing debug stage", (m: Record<string, unknown>) => {
      delete (m.ladder as Record<string, unknown>).debug;
    }],
    ["missing estimate stage", (m: Record<string, unknown>) => {
      delete (m.ladder as Record<string, unknown>).estimate;
    }],
    ["missing defend stage", (m: Record<string, unknown>) => {
      delete (m.ladder as Record<string, unknown>).defend;
    }],
    ["debug without prediction requirement", (m: Record<string, unknown>) => {
      (m.ladder as { debug: { predictionRequired: boolean } }).debug.predictionRequired = false;
    }],
    ["empty derive items", (m: Record<string, unknown>) => {
      (m.ladder as { derive: { itemIds: string[] } }).derive.itemIds = [];
    }],
    ["no labs", (m: Record<string, unknown>) => {
      m.labIds = [];
    }],
    ["bad tier", (m: Record<string, unknown>) => {
      m.tier = "D";
    }],
    ["non-integer time budget", (m: Record<string, unknown>) => {
      m.timeBudgetMin = 12.5;
    }],
  ])("rejects %s", (_label, patch) => {
    expect(mutated(patch)).toBe(false);
  });
});

interface Frontmatter {
  data: Record<string, unknown>;
  content: string;
}

function readM3(): Frontmatter {
  const parsed = matter(readRootText("src/content/modules/m3-attention.mdx"));
  return { data: parsed.data, content: parsed.content };
}

describe("AC-G-01 / AC-M3: the M3 lesson module", () => {
  it("has a manifest that satisfies the schema and the 1A decisions", () => {
    const { data } = readM3();
    const parsed = moduleManifestSchema.parse(data);
    expect(parsed.id).toBe("M3-ATTN");
    expect(parsed.slug).toBe("m3-attention");
    expect(parsed.prerequisites).toEqual([]);
    expect(parsed.labIds).toContain("attention-rope");
    expect(parsed.ladder.implement.exerciseId).toBe("m3-attention");
    expect(parsed.ladder.estimate.toleranceLog10).toBe(0.18);
    expect(parsed.objectives.length).toBeGreaterThanOrEqual(3);
    expect(parsed.sources.length).toBeGreaterThanOrEqual(2);
  });

  it("emits the six lesson stages in canonical order", () => {
    const { content } = readM3();
    const ids = [
      "stage-intuition",
      "stage-derive",
      "stage-lab",
      "stage-implement",
      "stage-break",
      "stage-estimate-defend",
    ];
    const positions = ids.map((id) => content.search(new RegExp(`id=["']${id}["']`)));
    for (const position of positions) {
      expect(position).toBeGreaterThanOrEqual(0);
    }
    expect([...positions].sort((a, b) => a - b)).toEqual(positions);
  });

  it("contains display math for the scaled dot product", () => {
    const { content } = readM3();
    expect(content).toMatch(/\$\$[\s\S]*\\sqrt\{d_k\}[\s\S]*\$\$/);
  });
});

describe("Notation ledger and glossary", () => {
  interface Symbol {
    id: string;
    latex: string;
    name: string;
    nameEn: string;
    shape: string;
    definition: string;
    firstDefinedIn: string;
  }

  it("lists unique, fully described M3 symbols", () => {
    const ledger = readRootJson<{ schemaVersion: number; symbols: Symbol[] }>(
      "src/content/glossary/notation.json",
    );
    expect(ledger.schemaVersion).toBe(1);
    const ids = ledger.symbols.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const required of ["d_k", "d_model", "h", "n", "Q", "K", "V", "W_O"]) {
      expect(ids, required).toContain(required);
    }
    for (const symbol of ledger.symbols) {
      for (const field of [
        "latex",
        "name",
        "nameEn",
        "shape",
        "definition",
        "firstDefinedIn",
      ] as const) {
        expect(symbol[field], `${symbol.id}.${field}`).toBeTruthy();
      }
      expect(symbol.nameEn).toMatch(/[A-Za-z]/);
      expect(symbol.firstDefinedIn).toBe("M3-ATTN");
    }
  });

  it("gives every glossary term an English counterpart and a real home", () => {
    const terms = readRootJson<{
      schemaVersion: number;
      terms: { id: string; ja: string; en: string; definedIn: string }[];
    }>("src/content/glossary/terms.json");
    expect(terms.schemaVersion).toBe(1);
    expect(terms.terms.length).toBeGreaterThan(0);
    const ids = terms.terms.map((t) => t.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const term of terms.terms) {
      expect(term.ja).toBeTruthy();
      expect(term.en).toMatch(/[A-Za-z]/);
      expect(term.definedIn).toBe("M3-ATTN");
    }
  });
});

describe("Exercise bundle (structure only; execution lives in tests/numerical)", () => {
  interface Exercise {
    id: string;
    tier: string;
    title: string;
    entryPoints: string[];
    starterCode: string;
    referenceSolution: string;
    hiddenTests: string;
    mutants: { id: string; description: string; code: string }[];
  }
  const exercise = () =>
    readRootJson<Exercise>("src/content/exercises/m3-attention.json");

  it("declares the exercise and its entry points", () => {
    const data = exercise();
    expect(data.id).toBe("m3-attention");
    expect(data.tier).toBe("A");
    expect(data.entryPoints).toEqual([
      "scaled_dot_product_attention",
      "multi_head_attention",
    ]);
    for (const code of [data.starterCode, data.referenceSolution]) {
      for (const entry of data.entryPoints) {
        expect(code).toContain(`def ${entry}(`);
      }
    }
  });

  it("ships at least eight hidden tests and five distinct mutants", () => {
    const data = exercise();
    const testCount = (data.hiddenTests.match(/^def test_\w+\(\s*\)\s*:/gm) ?? [])
      .length;
    expect(testCount).toBeGreaterThanOrEqual(8);
    expect(data.mutants.length).toBeGreaterThanOrEqual(5);
    const ids = data.mutants.map((m) => m.id);
    expect(new Set(ids).size).toBe(ids.length);
    const codes = new Set(data.mutants.map((m) => m.code));
    expect(codes.size).toBe(data.mutants.length);
    for (const mutant of data.mutants) {
      expect(mutant.code).not.toBe(data.referenceSolution);
      expect(mutant.description).toMatch(/[\u3040-\u30ff\u4e00-\u9fff]/);
    }
  });

  it("keeps hidden tests free of I/O, network and wall-clock randomness", () => {
    const { hiddenTests } = exercise();
    expect(hiddenTests).not.toMatch(/\b(?:open|input)\s*\(/);
    expect(hiddenTests).not.toMatch(/\bimport\s+(?:os|sys|socket|urllib|requests|subprocess)\b/);
    expect(hiddenTests).not.toMatch(/\btime\.time\b|\bnp\.random\.(?:rand|randn|seed)\b/);
  });
});

describe("Quiz bundle", () => {
  it("has at least five well-formed items", () => {
    const quiz = readRootJson<{
      id: string;
      items: {
        id: string;
        prompt: string;
        choices: { id: string; text: string }[];
        correctChoiceId: string;
        explanation: string;
      }[];
    }>("src/content/quizzes/m3-attention.json");
    expect(quiz.id).toBe("m3-attention");
    expect(quiz.items.length).toBeGreaterThanOrEqual(5);
    const ids = quiz.items.map((i) => i.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const item of quiz.items) {
      expect(item.choices.length).toBeGreaterThanOrEqual(2);
      expect(item.choices.map((c) => c.id)).toContain(item.correctChoiceId);
      expect(item.prompt).toBeTruthy();
      expect(item.explanation).toBeTruthy();
    }
  });
});

describe("Generated conceptual figures", () => {
  interface Figure {
    id: string;
    prompt: string;
    model: string;
    sha256: string;
    alt: string;
    kind: string;
    file: string;
  }

  it("has hashed, described files that exist", () => {
    const manifest = readRootJson<{ schemaVersion: number; figures: Figure[] }>(
      "src/content/figures/generated.json",
    );
    expect(manifest.schemaVersion).toBe(1);
    expect(manifest.figures.length).toBeGreaterThanOrEqual(1);
    const ids = manifest.figures.map((f) => f.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const figure of manifest.figures) {
      expect(figure.kind).toBe("conceptual");
      expect(figure.prompt).toBeTruthy();
      expect(figure.model).toBeTruthy();
      expect(figure.alt).toMatch(/[\u3040-\u30ff\u4e00-\u9fff]/);
      expect(figure.file).toMatch(/^figures\/[\w.-]+\.(?:webp|png|jpg|jpeg|avif)$/);
      const absolute = rootPath("public", figure.file);
      expect(existsSync(absolute), figure.file).toBe(true);
      const digest = createHash("sha256")
        .update(readFileSync(absolute))
        .digest("hex");
      expect(figure.sha256).toBe(digest);
      expect(figure.sha256).toMatch(/^[0-9a-f]{64}$/);
    }
  });
});
