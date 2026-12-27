import { execFile } from "node:child_process";
import {
  appendFileSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  NEW_SLUGS,
  SCHEMAS,
  loadFixture,
  readFixtureBytes,
  repoPath,
} from "../helpers/b-num-fixtures";
import { cleanPythonEnv } from "../helpers/python";

interface Outcome {
  code: number;
  stdout: string;
  stderr: string;
  ms: number;
}

function runGenerator(args: string[]): Promise<Outcome> {
  const started = Date.now();
  return new Promise((resolve) => {
    execFile(
      "python3",
      ["-B", "-P", repoPath("scripts", "generate-reference.py"), ...args],
      {
        cwd: repoPath("."),
        timeout: 300_000,
        maxBuffer: 32 * 1024 * 1024,
        env: cleanPythonEnv(),
      },
      (error, stdout, stderr) => {
        const code =
          error === null
            ? 0
            : typeof error.code === "number"
              ? error.code
              : 1;
        resolve({ code, stdout, stderr, ms: Date.now() - started });
      },
    );
  });
}

function tempDir(label: string): string {
  return mkdtempSync(join(tmpdir(), `b-gen-${label}-`));
}

function readBytes(root: string, dir: string, slug: string): Buffer {
  return readFileSync(join(root, dir, "fixtures", `${slug}.json`));
}

const GENERATED_TIMEOUT = 600_000;

describe("AC-N generator entry and size (decision D8)", () => {
  it("keeps scripts/generate-reference.py below 60,000 characters", () => {
    const text = readFileSync(
      repoPath("scripts", "generate-reference.py"),
      "utf8",
    );
    expect(text.length).toBeLessThan(60_000);
  });

  it("ships the real training module the replay tests import", () => {
    expect(existsSync(repoPath("scripts", "real_training.py"))).toBe(true);
  });
});

describe("AC-N generator purity (decision section 4.1)", () => {
  const scripts = readdirSync(repoPath("scripts")).filter((f) =>
    f.endsWith(".py"),
  );

  it("finds generator modules", () => {
    expect(scripts).toContain("generate-reference.py");
  });

  const banned: [string, RegExp][] = [
    [
      "non NumPy numeric or network import",
      /^\s*(?:import|from)\s+(?:torch|scipy|sklearn|jax|tensorflow|pandas|requests|urllib|socket|http)\b/m,
    ],
    ["wall clock", /\btime\.time\s*\(|\bdatetime\.(?:now|utcnow|today)\b/],
    [
      "legacy global random state",
      /\b(?:np|numpy)\.random\.(?:seed|rand|randn|randint|random|choice|shuffle|permutation|normal|uniform|RandomState)\b|\bRandomState\b/,
    ],
  ];

  for (const [label, pattern] of banned) {
    it(`has no ${label}`, () => {
      for (const file of scripts) {
        const text = readFileSync(repoPath("scripts", file), "utf8");
        expect(pattern.test(text), `${file}: ${label}`).toBe(false);
      }
    });
  }

  it("uses numpy default_rng with recorded seeds", () => {
    const all = scripts
      .map((f) => readFileSync(repoPath("scripts", f), "utf8"))
      .join("\n");
    expect(all).toMatch(/default_rng\s*\(/);
  });
});

describe("AC-N fixture files, provenance and mirrors", () => {
  for (const slug of NEW_SLUGS) {
    it(`${slug}: tests fixture parses with provenance header`, () => {
      const fixture = loadFixture(slug, SCHEMAS[slug]);
      expect(fixture.schemaVersion).toBe(1);
      expect(fixture.generator).toBe("scripts/generate-reference.py");
    });

    it(`${slug}: public mirror is byte identical`, () => {
      const a = readFixtureBytes("tests", slug);
      const b = readFixtureBytes("public", slug);
      expect(Buffer.compare(a, b)).toBe(0);
    });

    it(`${slug}: contains only finite JSON numbers`, () => {
      const text = readFixtureBytes("tests", slug).toString("utf8");
      expect(/\b(?:NaN|-?Infinity)\b/.test(text)).toBe(false);
    });
  }
});

describe("AC-N generator determinism and --check (decision D8)", () => {
  it(
    "--check passes inside the 180 s budget",
    async () => {
      const outcome = await runGenerator(["--check"]);
      expect(outcome.code, outcome.stderr).toBe(0);
      expect(outcome.ms).toBeLessThan(180_000);
    },
    GENERATED_TIMEOUT,
  );

  it(
    "two --out-root generations are byte identical and equal the committed files",
    async () => {
      const a = tempDir("a");
      const b = tempDir("b");
      const first = await runGenerator(["--out-root", a]);
      expect(first.code, first.stderr).toBe(0);
      const second = await runGenerator(["--out-root", b]);
      expect(second.code, second.stderr).toBe(0);
      for (const slug of NEW_SLUGS) {
        for (const dir of ["tests", "public"]) {
          const x = readBytes(a, dir, slug);
          const y = readBytes(b, dir, slug);
          expect(Buffer.compare(x, y), `${dir}/${slug} rerun`).toBe(0);
          const committed = readFixtureBytes(dir as "tests" | "public", slug);
          expect(Buffer.compare(x, committed), `${dir}/${slug} committed`).toBe(
            0,
          );
        }
      }
      const m3 = readBytes(a, "tests", "m3-attention");
      expect(Buffer.compare(m3, readFixtureBytes("tests", "m3-attention"))).toBe(
        0,
      );
    },
    GENERATED_TIMEOUT,
  );

  it(
    "--check with --out-root rejects a drifted file and never rewrites it",
    async () => {
      const root = tempDir("drift");
      const made = await runGenerator(["--out-root", root]);
      expect(made.code, made.stderr).toBe(0);
      const target = join(root, "tests", "fixtures", "m8-eval-statistics.json");
      appendFileSync(target, " ");
      const before = readFileSync(target);
      const checked = await runGenerator(["--check", "--out-root", root]);
      expect(checked.code).not.toBe(0);
      expect(Buffer.compare(readFileSync(target), before)).toBe(0);
    },
    GENERATED_TIMEOUT,
  );

  it(
    "--fixtures-dir writes only m3-attention.json with unchanged bytes",
    async () => {
      const dir = tempDir("m3");
      const outcome = await runGenerator(["--fixtures-dir", dir]);
      expect(outcome.code, outcome.stderr).toBe(0);
      expect(readdirSync(dir)).toEqual(["m3-attention.json"]);
      expect(
        Buffer.compare(
          readFileSync(join(dir, "m3-attention.json")),
          readFixtureBytes("tests", "m3-attention"),
        ),
      ).toBe(0);
    },
    GENERATED_TIMEOUT,
  );

  it("rejects --fixtures-dir together with --out-root", async () => {
    const outcome = await runGenerator([
      "--fixtures-dir",
      tempDir("x"),
      "--out-root",
      tempDir("y"),
    ]);
    expect(outcome.code).not.toBe(0);
  });
});
