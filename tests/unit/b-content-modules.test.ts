// AC-G-01 data checks, D1 identity, Stage A/B rules, X6 static consistency, anti-slop hygiene for all eight modules.
// Reads committed content lazily inside each test. Contract: .omc/r3-1b/domain-contracts.md section 2.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import matter from "gray-matter";
import { describe, expect, it } from "vitest";
import { moduleManifestSchema } from "../../src/domain/curriculum/manifest";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));

interface ModuleSpec {
  id: string;
  slug: string;
  phase: number;
  prerequisites: readonly string[];
  isNew: boolean;
}

const MODULES: readonly ModuleSpec[] = [
  { id: "M1-AUTOGRAD", slug: "m1-autograd", phase: 0, prerequisites: ["M3-ATTN"], isNew: true },
  { id: "M2-BPE", slug: "m2-bpe", phase: 0, prerequisites: ["M3-ATTN"], isNew: true },
  { id: "M3-ATTN", slug: "m3-attention", phase: 1, prerequisites: [], isNew: false },
  { id: "M4-GPT", slug: "m4-transformer-gpt", phase: 2, prerequisites: ["M1-AUTOGRAD", "M2-BPE"], isNew: true },
  { id: "M5-TRAIN", slug: "m5-training-bugzoo", phase: 2, prerequisites: ["M4-GPT"], isNew: true },
  { id: "M6-SAMPLE", slug: "m6-sampling-kvcache", phase: 3, prerequisites: ["M4-GPT"], isNew: true },
  { id: "M7-SCALE", slug: "m7-scaling-estimation", phase: 4, prerequisites: ["M5-TRAIN", "M6-SAMPLE"], isNew: true },
  { id: "M8-EVAL", slug: "m8-eval-statistics", phase: 4, prerequisites: ["M5-TRAIN"], isNew: true },
];

const NEW_MODULES = MODULES.filter((m) => m.isNew);

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function readText(rel: string): string {
  return readFileSync(join(ROOT, rel), "utf8");
}

function readJson(rel: string): unknown {
  return JSON.parse(readText(rel));
}

function loadManifest(slug: string): Record<string, unknown> {
  const parsed = matter(readText(`src/content/modules/${slug}.mdx`), {});
  return structuredClone(parsed.data) as Record<string, unknown>;
}

function loadBody(slug: string): string {
  return matter(readText(`src/content/modules/${slug}.mdx`), {}).content;
}

function stripCodeFences(text: string): string {
  const out: string[] = [];
  let fence: string | null = null;
  for (const line of text.split("\n")) {
    const match = /^\s*(```+|~~~+)/.exec(line);
    if (fence === null) {
      if (match !== null) {
        fence = (match[1] ?? "```").slice(0, 3);
        continue;
      }
      out.push(line);
    } else if (match !== null && (match[1] ?? "").startsWith(fence)) {
      fence = null;
    }
  }
  return out.join("\n");
}

function walk(dir: string): string[] {
  const files: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) files.push(...walk(full));
    else files.push(full);
  }
  return files;
}

describe("AC-G-01 eight modules exist with D1 identity", () => {
  it("modules directory holds exactly the eight module files plus mini-capstone", () => {
    const files = readdirSync(join(ROOT, "src/content/modules"))
      .filter((f) => f.endsWith(".mdx"))
      .sort();
    const expected = [...MODULES.map((m) => `${m.slug}.mdx`), "mini-capstone.mdx"].sort();
    expect(files).toEqual(expected);
  });

  for (const spec of MODULES) {
    describe(spec.id, () => {
      it("manifest satisfies moduleManifestSchema and the D1 table", () => {
        const data = loadManifest(spec.slug);
        const parsed = moduleManifestSchema.safeParse(data);
        expect(parsed.success, parsed.success ? "" : JSON.stringify(parsed.error.issues)).toBe(true);
        if (!parsed.success) return;
        const manifest = parsed.data;
        expect(manifest.id).toBe(spec.id);
        expect(manifest.slug).toBe(spec.slug);
        expect(manifest.phase).toBe(spec.phase);
        expect(manifest.tier).toBe("A");
        expect([...manifest.prerequisites].sort()).toEqual([...spec.prerequisites].sort());
        expect(manifest.ladder.implement.exerciseId).toBe(spec.slug);
        expect(manifest.ladder.estimate.toleranceLog10).toBe(0.18);
        expect(manifest.ladder.debug.predictionRequired).toBe(true);
        expect(manifest.objectives.length).toBeGreaterThanOrEqual(3);
        expect(manifest.sources.length).toBeGreaterThanOrEqual(2);
        expect(manifest.labIds.length).toBeGreaterThanOrEqual(1);
        for (const objective of manifest.objectives) expect(objective.description.trim().length).toBeGreaterThan(0);
      });

      it("exercise file uses exactly the M3 key set and has hidden tests and at least 5 mutants", () => {
        const reference = readJson("src/content/exercises/m3-attention.json");
        const exercise = readJson(`src/content/exercises/${spec.slug}.json`);
        expect(isRecord(reference) && isRecord(exercise)).toBe(true);
        if (!isRecord(reference) || !isRecord(exercise)) return;
        expect(Object.keys(exercise).sort()).toEqual(Object.keys(reference).sort());
        expect(exercise["id"]).toBe(spec.slug);
        expect(exercise["tier"]).toBe("A");
        for (const key of ["title", "starterCode", "referenceSolution", "hiddenTests"]) {
          const value = exercise[key];
          expect(typeof value === "string" && value.trim().length > 0, `${key} must be a non-empty string`).toBe(true);
        }
        const entryPoints = exercise["entryPoints"];
        expect(Array.isArray(entryPoints) && entryPoints.length >= 1 && entryPoints.every((e) => typeof e === "string")).toBe(true);
        const tests = (String(exercise["hiddenTests"]).match(/^def test_\w+\(\)\s*:/gm) ?? []).length;
        expect(tests, "hiddenTests must define 8 or more zero-argument test_ functions").toBeGreaterThanOrEqual(8);
        const mutants = exercise["mutants"];
        expect(Array.isArray(mutants)).toBe(true);
        if (!Array.isArray(mutants)) return;
        expect(mutants.length).toBeGreaterThanOrEqual(5);
        const mutantIds = new Set<string>();
        for (const mutant of mutants as unknown[]) {
          expect(isRecord(mutant)).toBe(true);
          if (!isRecord(mutant)) continue;
          expect(Object.keys(mutant).sort()).toEqual(["code", "description", "id"]);
          expect(typeof mutant["id"] === "string" && mutant["id"].length > 0).toBe(true);
          mutantIds.add(String(mutant["id"]));
          expect(typeof mutant["code"] === "string" && mutant["code"].trim().length > 0).toBe(true);
          expect(/[\u3040-\u30ff\u4e00-\u9fff]/.test(String(mutant["description"])), "mutant description must be Japanese").toBe(true);
        }
        expect(mutantIds.size).toBe(mutants.length);
      });

      it("quiz file has at least 5 well-formed items", () => {
        const quiz = readJson(`src/content/quizzes/${spec.slug}.json`);
        expect(isRecord(quiz)).toBe(true);
        if (!isRecord(quiz)) return;
        expect(quiz["id"]).toBe(spec.slug);
        const items = quiz["items"];
        expect(Array.isArray(items) && items.length >= 5).toBe(true);
        if (!Array.isArray(items)) return;
        const itemIds = new Set<string>();
        for (const item of items as unknown[]) {
          expect(isRecord(item)).toBe(true);
          if (!isRecord(item)) continue;
          expect(typeof item["id"] === "string" && item["id"].length > 0).toBe(true);
          itemIds.add(String(item["id"]));
          expect(typeof item["prompt"] === "string" && item["prompt"].trim().length > 0).toBe(true);
          expect(typeof item["explanation"] === "string" && item["explanation"].trim().length > 0).toBe(true);
          const choices = item["choices"];
          expect(Array.isArray(choices) && choices.length >= 2).toBe(true);
          if (!Array.isArray(choices)) continue;
          const choiceIds = (choices as unknown[]).map((c) => (isRecord(c) ? c["id"] : undefined));
          expect(choiceIds.every((id) => typeof id === "string" && id.length > 0)).toBe(true);
          expect(new Set(choiceIds).size).toBe(choiceIds.length);
          expect(choiceIds).toContain(item["correctChoiceId"]);
        }
        expect(itemIds.size).toBe(items.length);
      });
    });
  }
});

describe("D7 case counts and opaque Bug Zoo case ids", () => {
  it("debug case counts: M1 has 3, M5 has 8, M8 has 12, all unique", () => {
    const expected: Record<string, number> = { "m1-autograd": 3, "m5-training-bugzoo": 8, "m8-eval-statistics": 12 };
    for (const [slug, count] of Object.entries(expected)) {
      const parsed = moduleManifestSchema.safeParse(loadManifest(slug));
      expect(parsed.success, slug).toBe(true);
      if (!parsed.success) continue;
      const caseIds = parsed.data.ladder.debug.caseIds;
      expect(caseIds, slug).toHaveLength(count);
      expect(new Set(caseIds).size, `${slug} case ids unique`).toBe(count);
    }
  });

  it("M5 case ids never name the cause", () => {
    const parsed = moduleManifestSchema.safeParse(loadManifest("m5-training-bugzoo"));
    expect(parsed.success).toBe(true);
    if (!parsed.success) return;
    const causeWords = new Set([
      "lr", "learning", "rate", "high", "large", "zero", "grad", "gradient", "zerograd", "mask", "causal", "nomask", "target",
      "targets", "shift", "shifted", "label", "labels", "offset", "softmax", "axis", "dim", "position", "positional", "pos",
      "embedding", "leak", "leakage", "val", "valid", "validation", "train", "warmup", "diverge", "divergence", "overflow",
      "bug", "forgot", "missing", "wrong",
    ]);
    for (const id of parsed.data.ladder.debug.caseIds) {
      const tokens = id.toLowerCase().split(/[^a-z0-9]+/).filter((t) => t.length > 0);
      const offending = tokens.filter((t) => causeWords.has(t));
      expect(offending, `case id "${id}" reveals its cause`).toEqual([]);
    }
  });
});

describe("AC-G-01 Stage A vignette and Stage B display formula in mdx source", () => {
  function stageStart(text: string, key: string, from: number): number {
    const attr = new RegExp(`\\bid\\s*=\\s*["']${key}["']`);
    const rest = text.slice(from);
    const match = attr.exec(rest);
    if (match !== null) return from + match.index;
    const plain = rest.indexOf(key);
    return plain < 0 ? -1 : from + plain;
  }

  function stagePositions(text: string): number[] {
    const keys = ["stage-intuition", "stage-derive", "stage-lab", "stage-implement", "stage-break", "stage-estimate-defend"];
    const out: number[] = [];
    let cursor = 0;
    for (const key of keys) {
      const at = stageStart(text, key, cursor);
      out.push(at);
      if (at >= 0) cursor = at + key.length;
    }
    return out;
  }

  for (const spec of MODULES) {
    it(`${spec.id}: six stage ids appear in order in the mdx source`, () => {
      const positions = stagePositions(loadBody(spec.slug));
      expect(positions.every((p) => p >= 0), `positions ${positions.join(",")}`).toBe(true);
      for (let i = 1; i < positions.length; i += 1) {
        expect(positions[i] ?? -1).toBeGreaterThan(positions[i - 1] ?? Number.POSITIVE_INFINITY);
      }
    });

    it(`${spec.id}: Stage B contains at least one display formula`, () => {
      const body = loadBody(spec.slug);
      const [, derive, lab] = stagePositions(body);
      expect(derive !== undefined && derive >= 0 && lab !== undefined && lab > derive).toBe(true);
      const slice = stripCodeFences(body.slice(derive ?? 0, lab ?? 0));
      const delimiters = (slice.match(/\$\$/g) ?? []).length;
      expect(delimiters, "Stage B needs at least one $$ ... $$ block").toBeGreaterThanOrEqual(2);
    });
  }

  for (const spec of NEW_MODULES) {
    it(`${spec.id}: Stage A shows its vignette figure id "${spec.slug}-vignette"`, () => {
      const body = loadBody(spec.slug);
      const [intuition, derive] = stagePositions(body);
      expect(intuition !== undefined && intuition >= 0 && derive !== undefined && derive > intuition).toBe(true);
      const slice = body.slice(intuition ?? 0, derive ?? 0);
      expect(slice.includes(`${spec.slug}-vignette`)).toBe(true);
    });
  }
});

describe("X6 static consistency of MathExplain tags (validator recomputation is covered by the mutation tests)", () => {
  interface Tag {
    attrs: Record<string, string>;
  }

  function extractTags(body: string): Tag[] {
    const tags: Tag[] = [];
    const tagRe = /<MathExplain\b([\s\S]*?)\/>/g;
    let m: RegExpExecArray | null = tagRe.exec(body);
    while (m !== null) {
      const attrs: Record<string, string> = {};
      const attrRe = /([A-Za-z][\w-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
      let a: RegExpExecArray | null = attrRe.exec(m[1] ?? "");
      while (a !== null) {
        attrs[a[1] ?? ""] = a[2] ?? a[3] ?? "";
        a = attrRe.exec(m[1] ?? "");
      }
      tags.push({ attrs });
      m = tagRe.exec(body);
    }
    return tags;
  }

  function close(actual: unknown, expected: unknown): boolean {
    if (typeof actual === "number" && typeof expected === "number") {
      return Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
    }
    if (Array.isArray(actual) && Array.isArray(expected)) {
      return actual.length === expected.length && actual.every((v, i) => close(v, expected[i]));
    }
    if (isRecord(actual) && isRecord(expected)) {
      const ak = Object.keys(actual);
      const ek = Object.keys(expected);
      return ak.length === ek.length && ak.every((k, i) => k === ek[i] && close(actual[k], expected[k]));
    }
    return false;
  }

  function numbers(v: unknown): number[] {
    if (!Array.isArray(v) || !v.every((x) => typeof x === "number")) throw new Error("expected an array of numbers");
    return v as number[];
  }

  function rows(v: unknown): number[][] {
    if (!Array.isArray(v)) throw new Error("expected a matrix");
    return v.map(numbers);
  }

  function num(v: unknown): number {
    if (typeof v !== "number") throw new Error("expected a number");
    return v;
  }

  /** Independent recomputation for the elementary kinds only. Returns null for kinds that need src/numerics. */
  function recompute(kind: string, inputs: Record<string, unknown>): Record<string, unknown> | null {
    switch (kind) {
      case "dot-product": {
        const q = numbers(inputs["q"]);
        const k = numbers(inputs["k"]);
        return { score: q.reduce((sum, value, i) => sum + value * (k[i] ?? Number.NaN), 0) };
      }
      case "scale":
        return { scaled: num(inputs["score"]) / Math.sqrt(num(inputs["dK"])) };
      case "dot-variance": {
        const dK = num(inputs["dK"]);
        return { variance: dK, scaledVariance: dK / Math.sqrt(dK) ** 2 };
      }
      case "softmax": {
        const scores = numbers(inputs["scores"]);
        const peak = Math.max(...scores);
        const exps = scores.map((s) => Math.exp(s - peak));
        const total = exps.reduce((a, b) => a + b, 0);
        return { weights: exps.map((e) => e / total) };
      }
      case "matmul": {
        const a = rows(inputs["a"]);
        const b = rows(inputs["b"]);
        const cols = b[0]?.length ?? 0;
        return {
          product: a.map((row) =>
            Array.from({ length: cols }, (_, j) => row.reduce((sum, value, k) => sum + value * (b[k]?.[j] ?? Number.NaN), 0)),
          ),
        };
      }
      case "score-matrix-bytes":
        return {
          bytes:
            num(inputs["batch"]) * num(inputs["heads"]) * num(inputs["seqLen"]) ** 2 * num(inputs["bytesPerElement"]),
        };
      default:
        return null;
    }
  }

  const SOURCES = [...MODULES.map((m) => ({ label: m.id, file: `src/content/modules/${m.slug}.mdx` })), { label: "mini-capstone", file: "src/content/modules/mini-capstone.mdx" }];

  for (const source of SOURCES) {
    it(`${source.label}: one MathExplain per display formula with parseable inputs and result`, () => {
      const body = stripCodeFences(matter(readText(source.file), {}).content);
      const delimiters = (body.match(/\$\$/g) ?? []).length;
      expect(delimiters % 2, "unbalanced $$ delimiters").toBe(0);
      const tags = extractTags(body);
      expect(tags.length, "number of MathExplain tags must equal number of display formulas").toBe(delimiters / 2);
      for (const tag of tags) {
        const kind = tag.attrs["kind"] ?? "";
        expect(kind.length, "MathExplain needs kind").toBeGreaterThan(0);
        const inputs: unknown = JSON.parse(tag.attrs["inputs"] ?? "null");
        const result: unknown = JSON.parse(tag.attrs["result"] ?? "null");
        expect(isRecord(inputs) && isRecord(result), `${kind}: inputs and result must be JSON objects`).toBe(true);
        if (!isRecord(inputs) || !isRecord(result)) continue;
        const expected = recompute(kind, inputs);
        if (expected !== null) expect(close(result, expected), `${kind} result must equal the recomputation`).toBe(true);
      }
    });
  }
});

describe("anti-slop hygiene of everything under src/content", () => {
  const TEXT_EXTENSIONS = [".mdx", ".md", ".json", ".txt", ".yaml", ".yml"];

  function contentFiles(): string[] {
    return walk(join(ROOT, "src/content")).filter((f) => TEXT_EXTENSIONS.some((ext) => f.endsWith(ext)));
  }

  it("contains no em-dash (U+2014), including decoded JSON strings", () => {
    const offenders: string[] = [];
    for (const file of contentFiles()) {
      const raw = readFileSync(file, "utf8");
      let decoded = raw;
      if (file.endsWith(".json")) decoded = JSON.stringify(JSON.parse(raw));
      if (raw.includes("\u2014") || decoded.includes("\u2014")) offenders.push(file.slice(ROOT.length));
    }
    expect(offenders).toEqual([]);
  });

  it("contains no emoji characters (D10: tests use escape sequences only)", () => {
    const emoji = /\p{Emoji_Presentation}|\uFE0F|\u20E3/u;
    const offenders: string[] = [];
    for (const file of contentFiles()) {
      if (emoji.test(readFileSync(file, "utf8"))) offenders.push(file.slice(ROOT.length));
    }
    expect(offenders).toEqual([]);
  });
});
