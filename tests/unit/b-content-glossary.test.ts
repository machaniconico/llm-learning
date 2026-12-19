// Decision D3: terms-1b.json and notation-1b.json extend the byte-frozen M3 glossary files.
// Contract: .omc/r3-1b/domain-contracts.md section 2.4.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCOPE = ["M1-AUTOGRAD", "M2-BPE", "M4-GPT", "M5-TRAIN", "M6-SAMPLE", "M7-SCALE", "M8-EVAL"];

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function readJson(rel: string): Record<string, unknown> {
  const parsed: unknown = JSON.parse(readFileSync(join(ROOT, rel), "utf8"));
  if (!isRecord(parsed)) throw new Error(`${rel} must be a JSON object`);
  return parsed;
}

function list(root: Record<string, unknown>, key: string, rel: string): Record<string, unknown>[] {
  const value = root[key];
  if (!Array.isArray(value)) throw new Error(`${rel} needs a ${key} array`);
  return (value as unknown[]).map((entry, index) => {
    if (!isRecord(entry)) throw new Error(`${rel} ${key}[${index}] must be an object`);
    return entry;
  });
}

describe("terms-1b.json (D3)", () => {
  const FILE = "src/content/glossary/terms-1b.json";

  it("has schemaVersion 1 and a scope listing exactly the seven new module ids", () => {
    const root = readJson(FILE);
    expect(root["schemaVersion"]).toBe(1);
    const scope = root["scope"];
    expect(Array.isArray(scope)).toBe(true);
    expect([...(Array.isArray(scope) ? (scope as unknown[]) : [])].sort()).toEqual([...SCOPE].sort());
  });

  it("every term has id, ja, en with ASCII letters, and a definedIn inside the scope", () => {
    const terms = list(readJson(FILE), "terms", FILE);
    expect(terms.length).toBeGreaterThan(0);
    for (const term of terms) {
      for (const key of ["id", "ja", "en", "definedIn"]) {
        expect(typeof term[key] === "string" && String(term[key]).trim().length > 0, `${String(term["id"])}.${key}`).toBe(true);
      }
      expect(/[A-Za-z]/.test(String(term["en"])), `${String(term["id"])} en needs ASCII letters`).toBe(true);
      expect(SCOPE, `${String(term["id"])} definedIn`).toContain(term["definedIn"]);
      expect(Object.keys(term).sort()).toEqual(["definedIn", "en", "id", "ja"]);
    }
  });

  it("every scoped module defines at least one term", () => {
    const terms = list(readJson(FILE), "terms", FILE);
    for (const moduleId of SCOPE) {
      expect(terms.filter((t) => t.definedIn === moduleId).length, moduleId).toBeGreaterThanOrEqual(1);
    }
  });

  it("term ids are unique across the M3 file and the 1B file", () => {
    const m3 = list(readJson("src/content/glossary/terms.json"), "terms", "terms.json").map((t) => String(t["id"]));
    const b = list(readJson(FILE), "terms", FILE).map((t) => String(t["id"]));
    expect(new Set(b).size).toBe(b.length);
    expect(b.filter((id) => m3.includes(id))).toEqual([]);
  });

  it("no 1B term defines a module outside the scope and none redefines an M3 module", () => {
    const terms = list(readJson(FILE), "terms", FILE);
    expect(terms.filter((t) => t.definedIn === "M3-ATTN")).toEqual([]);
  });
});

describe("notation-1b.json (D3)", () => {
  const FILE = "src/content/glossary/notation-1b.json";
  const KEYS = ["definition", "firstDefinedIn", "id", "latex", "name", "nameEn", "shape"];

  it("has schemaVersion 1 and symbols with the same keys as notation.json", () => {
    const root = readJson(FILE);
    expect(root["schemaVersion"]).toBe(1);
    const symbols = list(root, "symbols", FILE);
    expect(symbols.length).toBeGreaterThan(0);
    const m3 = list(readJson("src/content/glossary/notation.json"), "symbols", "notation.json");
    const reference: Record<string, unknown> = m3[0] ?? {};
    expect(Object.keys(reference).sort()).toEqual(KEYS);
    for (const symbol of symbols) {
      expect(Object.keys(symbol).sort(), String(symbol["id"])).toEqual(KEYS);
      // field types mirror the byte-frozen M3 file (shape may be a string or a structured value there)
      for (const key of KEYS) {
        expect(typeof symbol[key], `${String(symbol["id"])}.${key} type`).toBe(typeof reference[key]);
      }
      for (const key of ["id", "latex", "name", "definition"]) {
        expect(String(symbol[key]).trim().length, `${String(symbol["id"])}.${key}`).toBeGreaterThan(0);
      }
      expect(/[A-Za-z]/.test(String(symbol["nameEn"])), `${String(symbol["id"])} nameEn needs ASCII letters`).toBe(true);
    }
  });

  it("firstDefinedIn is a scoped module and ids are unique across the union with notation.json", () => {
    const b = list(readJson(FILE), "symbols", FILE);
    const m3 = list(readJson("src/content/glossary/notation.json"), "symbols", "notation.json").map((s) => String(s["id"]));
    const ids = b.map((s) => String(s["id"]));
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids.filter((id) => m3.includes(id))).toEqual([]);
    for (const symbol of b) expect(SCOPE, String(symbol["id"])).toContain(symbol["firstDefinedIn"]);
  });
});
