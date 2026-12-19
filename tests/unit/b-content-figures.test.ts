// Decision section 6 Diagrams: eight cropped vignettes registered in generated.json by append.
// Contract: .omc/r3-1b/domain-contracts.md section 2.5. "No baked-in text" needs a human visual review (reported as a gap).
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const VIGNETTE_IDS = [
  "m1-autograd-vignette",
  "m2-bpe-vignette",
  "m4-transformer-gpt-vignette",
  "m5-training-bugzoo-vignette",
  "m6-sampling-kvcache-vignette",
  "m7-scaling-estimation-vignette",
  "m8-eval-statistics-vignette",
  "mini-capstone-vignette",
] as const;

interface Figure {
  id: string;
  prompt: string;
  model: string;
  sha256: string;
  alt: string;
  kind: string;
  file: string;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function loadFigures(): Figure[] {
  const raw: unknown = JSON.parse(readFileSync(join(ROOT, "src/content/figures/generated.json"), "utf8"));
  if (!isRecord(raw) || !Array.isArray(raw["figures"])) throw new Error("generated.json needs a figures array");
  expect(raw["schemaVersion"]).toBe(1);
  return (raw["figures"] as unknown[]).map((entry, index): Figure => {
    if (!isRecord(entry)) throw new Error(`figures[${index}] must be an object`);
    const out: Record<string, string> = {};
    for (const key of ["id", "prompt", "model", "sha256", "alt", "kind", "file"]) {
      const value = entry[key];
      if (typeof value !== "string") throw new Error(`figures[${index}].${key} must be a string`);
      out[key] = value;
    }
    return out as unknown as Figure;
  });
}

function sha256Of(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

function hasMagic(bytes: Buffer, ext: string): boolean {
  if (ext === "png") return bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  if (ext === "webp") return bytes.subarray(0, 4).toString("latin1") === "RIFF" && bytes.subarray(8, 12).toString("latin1") === "WEBP";
  return bytes[0] === 0xff && bytes[1] === 0xd8;
}

describe("generated.json: every registered figure is consistent with its file", () => {
  it("figure ids are unique and every entry is conceptual with a Japanese alt", () => {
    const figures = loadFigures();
    expect(new Set(figures.map((f) => f.id)).size).toBe(figures.length);
    for (const figure of figures) {
      expect(figure.kind, figure.id).toBe("conceptual");
      expect(/[\u3040-\u30ff\u4e00-\u9fff]/.test(figure.alt), `${figure.id} alt must be Japanese`).toBe(true);
      expect(figure.prompt.trim().length, `${figure.id} prompt`).toBeGreaterThan(0);
      expect(figure.model.trim().length, `${figure.id} model`).toBeGreaterThan(0);
    }
  });

  it("sha256 equals the real bytes of public/<file> for every entry", () => {
    for (const figure of loadFigures()) {
      expect(figure.sha256, `${figure.id} sha256 format`).toMatch(/^[0-9a-f]{64}$/);
      expect(sha256Of(join(ROOT, "public", figure.file)), figure.id).toBe(figure.sha256);
    }
  });
});

describe("eight 1B vignettes", () => {
  it("are all registered", () => {
    const ids = loadFigures().map((f) => f.id);
    for (const id of VIGNETTE_IDS) expect(ids, id).toContain(id);
  });

  it("each file is figures/<id>.(png|webp|jpg) and carries real image bytes", () => {
    const figures = loadFigures();
    for (const id of VIGNETTE_IDS) {
      const figure = figures.find((f) => f.id === id);
      expect(figure, id).toBeDefined();
      if (figure === undefined) continue;
      const match = new RegExp(`^figures/${id}\\.(png|webp|jpg|jpeg)$`).exec(figure.file);
      expect(match, `${id} file path ${figure.file}`).not.toBeNull();
      const bytes = readFileSync(join(ROOT, "public", figure.file));
      expect(bytes.length, id).toBeGreaterThan(1024);
      expect(hasMagic(bytes, match?.[1] ?? ""), `${id} magic bytes`).toBe(true);
    }
  });

  it("are eight separate crops: distinct bytes, distinct files, distinct alt text", () => {
    const figures = loadFigures().filter((f) => (VIGNETTE_IDS as readonly string[]).includes(f.id));
    expect(figures).toHaveLength(8);
    expect(new Set(figures.map((f) => f.sha256)).size).toBe(8);
    expect(new Set(figures.map((f) => f.file)).size).toBe(8);
    expect(new Set(figures.map((f) => f.alt)).size).toBe(8);
  });

  it("carry the plate prompt: exactly two plate prompts, each shared by four crops", () => {
    const figures = loadFigures().filter((f) => (VIGNETTE_IDS as readonly string[]).includes(f.id));
    const counts = new Map<string, number>();
    for (const figure of figures) counts.set(figure.prompt, (counts.get(figure.prompt) ?? 0) + 1);
    expect([...counts.values()].sort()).toEqual([4, 4]);
  });
});
