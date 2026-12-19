// AC-M7 Fermi templates: at least 30 parameterised templates with assumptions and recomputable reference answers.
// Contract: .omc/r3-1b/domain-contracts.md section 2.6. Formulas below are the spec formulas (6ND, 1A cost-models section 4).
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { gradeEstimate } from "../../src/domain/assessment/estimate-grader";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const KINDS = ["train-flops", "gpu-hours", "weight-bytes", "score-matrix-bytes", "kv-cache-bytes"] as const;

interface Template {
  id: string;
  moduleId: string;
  kind: string;
  title: string;
  prompt: string;
  params: Record<string, unknown>;
  unit: string;
  assumptions: string[];
  answer: number;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function loadTemplates(): Template[] {
  const raw: unknown = JSON.parse(readFileSync(join(ROOT, "src/content/estimates/fermi-templates.json"), "utf8"));
  if (!isRecord(raw) || !Array.isArray(raw["templates"])) throw new Error("fermi-templates.json needs a templates array");
  expect(raw["schemaVersion"]).toBe(1);
  return (raw["templates"] as unknown[]).map((entry, index): Template => {
    if (!isRecord(entry)) throw new Error(`templates[${index}] must be an object`);
    const strings = ["id", "moduleId", "kind", "title", "prompt", "unit"] as const;
    for (const key of strings) {
      if (typeof entry[key] !== "string") throw new Error(`templates[${index}].${key} must be a string`);
    }
    if (!isRecord(entry["params"])) throw new Error(`templates[${index}].params must be an object`);
    if (!Array.isArray(entry["assumptions"])) throw new Error(`templates[${index}].assumptions must be an array`);
    if (typeof entry["answer"] !== "number") throw new Error(`templates[${index}].answer must be a number`);
    return entry as unknown as Template;
  });
}

function positive(params: Record<string, unknown>, key: string): number {
  const value = params[key];
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    throw new Error(`param ${key} must be a positive finite number`);
  }
  return value;
}

/** Spec formulas only: 6ND, GPU hours at peak*utilization, bytes products, KV cache per 1A section 4. */
function recompute(kind: string, params: Record<string, unknown>): number {
  switch (kind) {
    case "train-flops":
      return 6 * positive(params, "params") * positive(params, "tokens");
    case "gpu-hours":
      return (6 * positive(params, "params") * positive(params, "tokens")) / (positive(params, "peakFlops") * positive(params, "utilization")) / 3600;
    case "weight-bytes":
      return positive(params, "params") * positive(params, "bytesPerParam");
    case "score-matrix-bytes":
      return positive(params, "batch") * positive(params, "heads") * positive(params, "seqLen") ** 2 * positive(params, "bytesPerElement");
    case "kv-cache-bytes": {
      const config = params["config"];
      if (!isRecord(config)) throw new Error("kv-cache-bytes needs params.config");
      const layers = positive(config, "layers");
      const headDim = positive(config, "headDim");
      const bytes = positive(config, "bytesPerElement");
      let perToken: number;
      switch (config["variant"]) {
        case "mha":
          perToken = 2 * layers * positive(config, "numHeads") * headDim * bytes;
          break;
        case "mqa":
          perToken = 2 * layers * headDim * bytes;
          break;
        case "gqa": {
          const kv = positive(config, "numKvHeads");
          if (positive(config, "numHeads") % kv !== 0) throw new Error("numKvHeads must divide numHeads");
          perToken = 2 * layers * kv * headDim * bytes;
          break;
        }
        case "mla":
          perToken = layers * (positive(config, "latentDim") + positive(config, "ropeDim")) * bytes;
          break;
        default:
          throw new Error("config.variant must be mha, mqa, gqa or mla");
      }
      return perToken * positive(params, "batch") * positive(params, "seqLen");
    }
    default:
      throw new Error(`unknown kind ${kind}`);
  }
}

function placeholders(prompt: string): string[] {
  return [...prompt.matchAll(/\{([A-Za-z_][A-Za-z0-9_]*)\}/g)].map((m) => m[1] ?? "");
}

describe("Fermi templates: structure", () => {
  it("has at least 30 templates with unique ids, all belonging to M7", () => {
    const templates = loadTemplates();
    expect(templates.length).toBeGreaterThanOrEqual(30);
    expect(new Set(templates.map((t) => t.id)).size).toBe(templates.length);
    for (const t of templates) {
      expect(t.id.trim().length, "id").toBeGreaterThan(0);
      expect(t.moduleId, t.id).toBe("M7-SCALE");
      expect(t.title.trim().length, `${t.id} title`).toBeGreaterThan(0);
      expect(t.unit.trim().length, `${t.id} unit`).toBeGreaterThan(0);
    }
  });

  it("every template names a supported kind", () => {
    for (const t of loadTemplates()) expect(KINDS as readonly string[], t.id).toContain(t.kind);
  });

  it("every template carries at least one non-empty Japanese assumption", () => {
    for (const t of loadTemplates()) {
      expect(t.assumptions.length, `${t.id} assumptions`).toBeGreaterThanOrEqual(1);
      for (const assumption of t.assumptions) {
        expect(typeof assumption === "string" && assumption.trim().length > 0, `${t.id} blank assumption`).toBe(true);
        expect(/[\u3040-\u30ff\u4e00-\u9fff]/.test(String(assumption)), `${t.id} assumption must be Japanese`).toBe(true);
      }
    }
  });

  it("every prompt is Japanese and parameterised: at least one placeholder, each bound to a numeric parameter", () => {
    for (const t of loadTemplates()) {
      expect(/[\u3040-\u30ff\u4e00-\u9fff]/.test(t.prompt), `${t.id} prompt must be Japanese`).toBe(true);
      const names = placeholders(t.prompt);
      expect(names.length, `${t.id} needs a {placeholder}`).toBeGreaterThanOrEqual(1);
      for (const name of names) {
        const value = t.params[name];
        expect(typeof value === "number" && Number.isFinite(value), `${t.id} placeholder {${name}} must name a numeric param`).toBe(true);
      }
    }
  });

  it("templates are not padded: (kind, params) pairs are all distinct", () => {
    const keys = loadTemplates().map((t) => `${t.kind}:${JSON.stringify(t.params)}`);
    expect(new Set(keys).size).toBe(keys.length);
  });
});

describe("Fermi templates: reference answers recompute from the spec formulas", () => {
  it("every stored answer equals the independent recomputation within 1e-9 relative", () => {
    for (const t of loadTemplates()) {
      const expected = recompute(t.kind, t.params);
      expect(Number.isFinite(t.answer) && t.answer > 0, `${t.id} answer must be positive and finite`).toBe(true);
      expect(Math.abs(t.answer - expected) / Math.abs(expected), `${t.id} answer ${t.answer} vs ${expected}`).toBeLessThanOrEqual(1e-9);
    }
  });

  it("every template is gradeable: its own answer is correct, 1.5x is correct, 10x is incorrect", () => {
    for (const t of loadTemplates()) {
      const base = { unit: t.unit, expectedUnit: t.unit, assumption: "仮定あり", expected: t.answer };
      expect(gradeEstimate({ ...base, answer: t.answer }).verdict, t.id).toBe("correct");
      expect(gradeEstimate({ ...base, answer: t.answer * 1.5 }).verdict, `${t.id} at 1.5x`).toBe("correct");
      expect(gradeEstimate({ ...base, answer: t.answer * 10 }).verdict, `${t.id} at 10x`).toBe("incorrect");
    }
  });
});

describe("M7 baseline from the spec", () => {
  it("7B parameters and 140B tokens give 5.88e21 FLOPs and about 13,088 GPU hours; an answer of 13,000 is correct", () => {
    const flops = recompute("train-flops", { params: 7e9, tokens: 140e9 });
    expect(flops / 5.88e21).toBeCloseTo(1, 12);
    const hours = recompute("gpu-hours", { params: 7e9, tokens: 140e9, peakFlops: 312e12, utilization: 0.4 });
    expect(Math.round(hours)).toBe(13088);
    const graded = gradeEstimate({
      answer: 13_000,
      expected: hours,
      unit: "GPU-hours",
      expectedUnit: "GPU-hours",
      assumption: "A100 の 312 TFLOPS、稼働率 40%",
    });
    expect(graded.verdict).toBe("correct");
  });

  it("the M6 estimate 32 layers, 4096 tokens, d=4096 without GQA in fp16 is 2 GiB per sequence", () => {
    const bytes = recompute("kv-cache-bytes", {
      batch: 1,
      seqLen: 4096,
      config: { variant: "mha", layers: 32, numHeads: 32, headDim: 128, bytesPerElement: 2 },
    });
    expect(bytes).toBe(2_147_483_648);
  });
});
