import { execFile } from "node:child_process";
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { z } from "zod";
import { repoPath, type NewSlug } from "./b-num-fixtures";
import { cleanPythonEnv } from "./python";

const run = promisify(execFile);

export const exerciseSchema = z.object({
  id: z.string().min(1),
  tier: z.literal("A"),
  title: z.string().min(1),
  entryPoints: z.array(z.string().min(1)).min(1),
  starterCode: z.string().min(1),
  referenceSolution: z.string().min(1),
  hiddenTests: z.string().min(1),
  mutants: z
    .array(
      z.object({
        id: z.string().min(1),
        description: z.string().min(1),
        code: z.string().min(1),
      }),
    )
    .min(5),
});
export type Exercise = z.infer<typeof exerciseSchema>;

export function exercisePath(slug: string): string {
  return repoPath("src", "content", "exercises", `${slug}.json`);
}

export function loadExercise(slug: string): Exercise {
  const raw = readFileSync(exercisePath(slug), "utf8");
  return exerciseSchema.parse(JSON.parse(raw) as unknown);
}

const testResult = z.object({
  name: z.string(),
  passed: z.boolean(),
  message: z.string(),
});
const hiddenRun = z.object({
  loaded: z.boolean(),
  error: z.string(),
  testNames: z.array(z.string()),
  results: z.array(testResult),
  durationMs: z.number(),
});
export type HiddenRun = z.infer<typeof hiddenRun>;

const reportSchema = z.object({
  slug: z.string(),
  referenceProbe: z.array(z.string()),
  referenceRuns: z.array(hiddenRun),
  starter: z.object({ probe: z.array(z.string()), hidden: hiddenRun }),
  shipped: z.array(
    z.object({
      id: z.string(),
      importable: z.boolean(),
      probe: z.array(z.string()),
      hidden: hiddenRun,
    }),
  ),
  generated: z.object({
    candidates: z.number(),
    evaluated: z.number(),
    discarded: z.number(),
    mutants: z.array(
      z.object({
        id: z.string(),
        desc: z.string(),
        probeFailed: z.boolean(),
        probe: z.array(z.string()),
        hiddenFailed: z.array(z.string()).nullable(),
        code: z.string().optional(),
      }),
    ),
  }),
});
export type HarnessReport = z.infer<typeof reportSchema>;

const cache = new Map<string, Promise<HarnessReport>>();

export interface HarnessOptions {
  maxMutants?: number;
  seed?: number;
  timeoutS?: number;
  budgetS?: number;
}

/** Runs the Python harness once per slug and caches the report. */
export function runHarness(
  slug: NewSlug,
  options: HarnessOptions = {},
): Promise<HarnessReport> {
  const key = `${slug}:${JSON.stringify(options)}`;
  const hit = cache.get(key);
  if (hit) return hit;
  const promise = (async () => {
    const exercise = loadExercise(slug);
    const dir = mkdtempSync(join(tmpdir(), `b-num-${slug}-`));
    const payloadPath = join(dir, "payload.json");
    const outPath = join(dir, "report.json");
    writeFileSync(
      payloadPath,
      JSON.stringify({
        slug,
        outPath,
        fixturesPath: repoPath("tests", "fixtures", `${slug}.json`),
        probePath: repoPath("tests", "helpers", `b-num-probe-${slug}.py`),
        reference: exercise.referenceSolution,
        starter: exercise.starterCode,
        hiddenTests: exercise.hiddenTests,
        shipped: exercise.mutants.map((m) => ({ id: m.id, code: m.code })),
        maxMutants: options.maxMutants ?? 60,
        seed: options.seed ?? 20261220,
        timeoutS: options.timeoutS ?? 8,
        budgetS: options.budgetS ?? 420,
        repeat: 3,
      }),
    );
    await run(
      "python3",
      ["-B", "-P", repoPath("tests", "helpers", "b-num-harness.py"), payloadPath],
      {
        cwd: dir,
        maxBuffer: 64 * 1024 * 1024,
        timeout: 900_000,
        env: cleanPythonEnv(),
      },
    );
    const parsed = reportSchema.parse(
      JSON.parse(readFileSync(outPath, "utf8")) as unknown,
    );
    const outDir = repoPath("test-results");
    mkdirSync(outDir, { recursive: true });
    writeFileSync(
      join(outDir, `b-num-kill-${slug}.json`),
      JSON.stringify(
        {
          slug,
          shipped: parsed.shipped.map((s) => ({
            id: s.id,
            importable: s.importable,
            killedBy: s.hidden.results
              .filter((r) => !r.passed)
              .map((r) => r.name),
          })),
          generated: {
            evaluated: parsed.generated.evaluated,
            genuine: parsed.generated.mutants.filter((m) => m.probeFailed)
              .length,
            survivors: parsed.generated.mutants
              .filter(
                (m) =>
                  m.probeFailed &&
                  (m.hiddenFailed === null || m.hiddenFailed.length === 0),
              )
              .map((m) => ({ id: m.id, desc: m.desc })),
          },
        },
        null,
        2,
      ),
    );
    return parsed;
  })();
  cache.set(key, promise);
  return promise;
}

export function failedNames(run1: HiddenRun): string[] {
  return run1.results.filter((r) => !r.passed).map((r) => r.name);
}

/** Runs Python without writing bytecode or prepending the script directory. */
export async function runPythonJson(
  script: string,
  args: string[],
  timeoutMs: number,
): Promise<unknown> {
  const { stdout } = await run("python3", ["-B", "-P", script, ...args], {
    maxBuffer: 64 * 1024 * 1024,
    timeout: timeoutMs,
    env: cleanPythonEnv(),
  });
  const line = stdout.trim().split("\n").pop() ?? "";
  return JSON.parse(line) as unknown;
}
