import { execFile } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

/** Ignore inherited Python settings while keeping hash seeding deterministic. */
export function cleanPythonEnv(): NodeJS.ProcessEnv {
  const env = Object.fromEntries(
    Object.entries(process.env).filter(([key]) => !key.startsWith("PYTHON")),
  );
  env.PYTHONHASHSEED = "0";
  return env;
}

export interface PythonRun {
  code: number | null;
  stdout: string;
  stderr: string;
  durationMs: number;
}

export interface HiddenTestResult {
  name: string;
  passed: boolean;
  message: string;
}

export interface HiddenTestReport {
  loadError: string | null;
  results: HiddenTestResult[];
  passed: number;
  total: number;
}

// Mirrors the harness convention in contracts.md section 6: solution and tests
// are exec'd in one namespace, then every zero-argument test_* runs in order.
const HARNESS = `
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
ns = {"__name__": "learner"}
out = {"loadError": None, "results": [], "passed": 0, "total": 0}
try:
    exec(compile(payload["solution"], "solution.py", "exec"), ns)
    exec(compile(payload["tests"], "hidden_tests.py", "exec"), ns)
except BaseException as e:
    out["loadError"] = type(e).__name__ + ": " + str(e)[:300]
else:
    names = [k for k, v in ns.items() if k.startswith("test_") and callable(v)]
    for name in names:
        try:
            ns[name]()
            out["results"].append({"name": name, "passed": True, "message": ""})
        except BaseException as e:
            msg = type(e).__name__ + ": " + str(e)[:200]
            out["results"].append({"name": name, "passed": False, "message": msg})
out["total"] = len(out["results"])
out["passed"] = sum(1 for r in out["results"] if r["passed"])
print(json.dumps(out))
`;

function execPython(
  args: string[],
  cwd: string,
  timeoutMs: number,
): Promise<PythonRun> {
  return new Promise((resolve) => {
    const started = performance.now();
    execFile(
      "python3",
      ["-B", ...args],
      {
        cwd,
        timeout: timeoutMs,
        maxBuffer: 256 * 1024 * 1024,
        env: cleanPythonEnv(),
      },
      (error, stdout, stderr) => {
        let code: number | null = 0;
        if (error) {
          code = typeof error.code === "number" ? error.code : null;
        }
        resolve({
          code,
          stdout,
          stderr,
          durationMs: performance.now() - started,
        });
      },
    );
  });
}

export async function withTempDir<T>(
  fn: (dir: string) => Promise<T>,
): Promise<T> {
  const dir = await mkdtemp(path.join(tmpdir(), "llm-learning-test-"));
  try {
    return await fn(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export function runPythonSource(
  source: string,
  args: string[] = [],
  timeoutMs = 120_000,
): Promise<PythonRun> {
  return withTempDir(async (dir) => {
    const file = path.join(dir, "main.py");
    await writeFile(file, source, "utf8");
    return execPython([file, ...args], dir, timeoutMs);
  });
}

export function runHiddenTests(
  solution: string,
  tests: string,
  timeoutMs = 120_000,
): Promise<{ report: HiddenTestReport; run: PythonRun }> {
  return withTempDir(async (dir) => {
    const harness = path.join(dir, "harness.py");
    const payload = path.join(dir, "payload.json");
    await writeFile(harness, HARNESS, "utf8");
    await writeFile(payload, JSON.stringify({ solution, tests }), "utf8");
    const run = await execPython([harness, payload], dir, timeoutMs);
    const lastLine = run.stdout.trim().split("\n").pop() ?? "";
    let report: HiddenTestReport;
    try {
      report = JSON.parse(lastLine) as HiddenTestReport;
    } catch {
      report = {
        loadError: `harness failed: ${run.stderr.slice(0, 300)}`,
        results: [],
        passed: 0,
        total: 0,
      };
    }
    return { report, run };
  });
}

export function runPythonJson<T>(
  source: string,
  input: unknown,
  extraArgs: string[] = [],
  timeoutMs = 120_000,
): Promise<T> {
  return withTempDir(async (dir) => {
    const script = path.join(dir, "main.py");
    const data = path.join(dir, "input.json");
    await writeFile(script, source, "utf8");
    await writeFile(data, JSON.stringify(input), "utf8");
    const run = await execPython([script, data, ...extraArgs], dir, timeoutMs);
    if (run.code !== 0) {
      throw new Error(`python failed (${run.code}): ${run.stderr}`);
    }
    return JSON.parse(run.stdout) as T;
  });
}
