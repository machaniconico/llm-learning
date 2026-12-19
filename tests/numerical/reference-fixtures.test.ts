import { execFile } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  M3_FIXTURE_PATH,
  loadM3Fixture,
  type M3Fixture,
} from "../helpers/fixtures";
import { readRootText } from "../helpers/files";
import { rootPath } from "../helpers/paths";
import { runPythonJson, withTempDir } from "../helpers/python";

interface Run {
  code: number;
  stdout: string;
  stderr: string;
}

function generator(args: string[]): Promise<Run> {
  return new Promise((resolve) => {
    execFile(
      "python3",
      ["-B", "scripts/generate-reference.py", ...args],
      { cwd: rootPath(), timeout: 180_000, maxBuffer: 64 * 1024 * 1024 },
      (error, stdout, stderr) => {
        const code = error ? (typeof error.code === "number" ? error.code : 1) : 0;
        resolve({ code, stdout, stderr });
      },
    );
  });
}

const FIXTURE_NAME = "m3-attention.json";
const SLOW = 240_000;

describe("N1 fixture provenance (generated, never hand edited)", () => {
  it("passes generate-reference.py --check against the committed fixtures", async () => {
    const out = await generator(["--check"]);
    expect(out.code, out.stderr).toBe(0);
  }, SLOW);

  it("is deterministic: two fresh generations are byte identical", async () => {
    await withTempDir(async (dir) => {
      const a = path.join(dir, "a");
      const b = path.join(dir, "b");
      mkdirSync(a);
      mkdirSync(b);
      expect((await generator(["--fixtures-dir", a])).code).toBe(0);
      expect((await generator(["--fixtures-dir", b])).code).toBe(0);
      const left = readFileSync(path.join(a, FIXTURE_NAME));
      const right = readFileSync(path.join(b, FIXTURE_NAME));
      expect(left.equals(right)).toBe(true);
      expect(left.equals(readFileSync(rootPath(...M3_FIXTURE_PATH)))).toBe(true);
    });
  }, SLOW);

  it("accepts an untouched copy and rejects a one-digit edit", async () => {
    await withTempDir(async (dir) => {
      const copy = path.join(dir, "fixtures");
      mkdirSync(copy);
      const target = path.join(copy, FIXTURE_NAME);
      copyFileSync(rootPath(...M3_FIXTURE_PATH), target);
      expect((await generator(["--check", "--fixtures-dir", copy])).code).toBe(0);

      const text = readFileSync(target, "utf8");
      const start = text.indexOf('"output"');
      expect(start).toBeGreaterThan(0);
      const offset = text.slice(start).search(/[0-9]/);
      const index = start + offset;
      const digit = Number(text[index]);
      const edited = `${text.slice(0, index)}${(digit + 1) % 10}${text.slice(index + 1)}`;
      writeFileSync(target, edited, "utf8");
      expect((await generator(["--check", "--fixtures-dir", copy])).code).not.toBe(0);
    });
  }, SLOW);

  it("fails --check when a fixture file is missing", async () => {
    await withTempDir(async (dir) => {
      const empty = path.join(dir, "empty");
      mkdirSync(empty);
      expect((await generator(["--check", "--fixtures-dir", empty])).code).not.toBe(0);
      expect(existsSync(path.join(empty, FIXTURE_NAME))).toBe(false);
    });
  }, SLOW);

  it("computes with NumPy from a fixed seed instead of embedding arrays", () => {
    const source = readRootText("scripts", "generate-reference.py");
    expect(source).toMatch(/import numpy as np|from numpy import/);
    expect(source).toMatch(/default_rng|RandomState|np\.random\.seed/);
    expect(source).toMatch(/--check/);
    expect(source).toMatch(/--fixtures-dir/);
    expect(source.length).toBeLessThan(60_000);
    const longNumericRun = /(?:-?\d+\.\d{4,}\s*,\s*){12,}/;
    expect(source).not.toMatch(longNumericRun);
  });
});

describe("N1 fixture schema", () => {
  const fixture = loadM3Fixture();

  it("carries provenance and an integer seed", () => {
    expect(fixture.schemaVersion).toBe(1);
    expect(fixture.generator).toBe("scripts/generate-reference.py");
    expect(fixture.numpyVersion).toMatch(/^\d+\.\d+/);
    expect(Number.isInteger(fixture.seed)).toBe(true);
  });

  it("meets the documented case counts", () => {
    expect(fixture.sdpa.length).toBeGreaterThanOrEqual(6);
    expect(fixture.sdpa.filter((c) => c.causal).length).toBeGreaterThanOrEqual(2);
    expect(fixture.sdpa.filter((c) => c.mask !== null).length).toBeGreaterThanOrEqual(1);
    expect(fixture.mha.length).toBeGreaterThanOrEqual(4);
    const heads = new Set(fixture.mha.map((c) => c.numHeads));
    for (const h of [1, 2, 4, 8]) {
      expect(heads.has(h), `heads ${h}`).toBe(true);
    }
    expect(fixture.mha.some((c) => c.causal)).toBe(true);
    expect(fixture.gqa.length).toBeGreaterThanOrEqual(3);
    const kvs = fixture.gqa.map((c) => c.numKvHeads);
    expect(kvs).toContain(1);
    expect(fixture.gqa.some((c) => c.numKvHeads === c.numHeads)).toBe(true);
    expect(
      fixture.gqa.some((c) => (c.numKvHeads ?? 0) > 1 && (c.numKvHeads ?? 0) < c.numHeads),
    ).toBe(true);
    expect(fixture.rope.length).toBeGreaterThanOrEqual(3);
    expect(fixture.ropeHelix.length).toBeGreaterThanOrEqual(10);
  });

  it("contains only finite numbers", () => {
    const walk = (value: unknown): void => {
      if (typeof value === "number") {
        expect(Number.isFinite(value)).toBe(true);
      } else if (Array.isArray(value)) {
        value.forEach(walk);
      } else if (value && typeof value === "object") {
        Object.values(value).forEach(walk);
      }
    };
    walk(fixture);
  });
});

const INDEPENDENT_CHECK = `
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[2])
from reference_impl import scaled_dot_product_attention as sdpa, multi_head_attention as mha

fx = json.load(open(sys.argv[1]))
worst = {"sdpa": 0.0, "mha": 0.0, "gqa": 0.0, "rope": 0.0, "helix": 0.0}

def gap(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))

for c in fx["sdpa"]:
    mask = None
    if c["mask"] is not None:
        mask = np.array(c["mask"], dtype=bool)
    elif c["causal"]:
        mask = np.tril(np.ones((len(c["q"]), len(c["k"])), dtype=bool))
    out, w = sdpa(np.array(c["q"]), np.array(c["k"]), np.array(c["v"]), mask)
    worst["sdpa"] = max(worst["sdpa"], gap(out, c["output"]), gap(w, c["weights"]))

for c in fx["mha"]:
    out = mha(np.array(c["x"]), np.array(c["wQ"]), np.array(c["wK"]), np.array(c["wV"]), np.array(c["wO"]), c["numHeads"], c["causal"])
    worst["mha"] = max(worst["mha"], gap(out, c["output"]))

for c in fx["gqa"]:
    x = np.array(c["x"]); h = c["numHeads"]; kv = c["numKvHeads"]
    d = x.shape[1]; dh = d // h
    q = x @ np.array(c["wQ"]); k = x @ np.array(c["wK"]); v = x @ np.array(c["wV"])
    n = x.shape[0]
    mask = np.tril(np.ones((n, n), dtype=bool)) if c["causal"] else None
    heads = []
    for i in range(h):
        g = i // (h // kv)
        o, _ = sdpa(q[:, i*dh:(i+1)*dh], k[:, g*dh:(g+1)*dh], v[:, g*dh:(g+1)*dh], mask)
        heads.append(o)
    out = np.concatenate(heads, axis=-1) @ np.array(c["wO"])
    worst["gqa"] = max(worst["gqa"], gap(out, c["output"]))

for c in fx["rope"]:
    x = np.array(c["x"]); d = x.shape[1]
    out = np.empty_like(x)
    for r, m in enumerate(c["positions"]):
        for i in range(d // 2):
            theta = c["base"] ** (-2.0 * i / d)
            a = m * theta
            x0, x1 = x[r, 2*i], x[r, 2*i+1]
            out[r, 2*i] = x0 * np.cos(a) - x1 * np.sin(a)
            out[r, 2*i+1] = x0 * np.sin(a) + x1 * np.cos(a)
    worst["rope"] = max(worst["rope"], gap(out, c["output"]))

for c in fx["ropeHelix"]:
    theta = c["base"] ** (-2.0 * c["pairIndex"] / c["headDim"])
    a = c["m"] * theta
    worst["helix"] = max(worst["helix"], abs(np.cos(a) - c["x"]), abs(np.sin(a) - c["y"]), abs(c["m"] - c["z"]))

print(json.dumps(worst))
`;

describe("N1 fixtures are real NumPy results (independent recomputation)", () => {
  it("matches an independent NumPy implementation to 1e-12", async () => {
    const worst = await runPythonJson<Record<string, number>>(
      INDEPENDENT_CHECK,
      JSON.parse(readFileSync(rootPath(...M3_FIXTURE_PATH), "utf8")) as M3Fixture,
      [rootPath("tests", "numerical", "python")],
    );
    for (const [name, value] of Object.entries(worst)) {
      expect(value, name).toBeLessThanOrEqual(1e-12);
    }
  }, SLOW);
});
