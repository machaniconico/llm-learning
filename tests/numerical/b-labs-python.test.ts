import { beforeAll, describe, expect, it } from "vitest";
import { NEW_SLUGS, at, type NewSlug } from "../helpers/b-num-fixtures";
import {
  failedNames,
  loadExercise,
  runHarness,
  type Exercise,
  type HarnessReport,
} from "../helpers/b-num-python";

const ENTRY_POINTS: Record<NewSlug, string[]> = {
  "m1-autograd": ["Value"],
  "m2-bpe": ["train_bpe", "encode", "decode"],
  "m4-transformer-gpt": ["gpt_forward", "init_params", "cross_entropy_loss"],
  "m5-training-bugzoo": [
    "adamw_step",
    "lr_at_step",
    "clip_global_norm",
    "overfit_single_batch",
  ],
  "m6-sampling-kvcache": ["incremental_logits"],
  "m7-scaling-estimation": ["training_flops", "gpu_hours", "fit_power_law"],
  "m8-eval-statistics": [
    "standard_error",
    "unpaired_z_test",
    "mcnemar_test",
    "bootstrap_ci",
    "required_sample_size",
  ],
};

const JAPANESE = /[\u3040-\u30ff\u4e00-\u9fff]/;
const FORBIDDEN_IN_TESTS: [string, RegExp][] = [
  ["file access", /\bopen\s*\(|\bpathlib\b|\bshutil\b/],
  ["network or process access", /\bsocket\b|\burllib\b|\brequests\b|\bsubprocess\b|\bhttp\b/],
  ["dynamic code", /\beval\s*\(|__import__|\bcompile\s*\(/],
  ["sleep", /\btime\.sleep\b/],
  ["legacy random", /\bnp\.random\.(?:seed|rand|randn|randint|random|choice|normal|uniform)\b|\bnumpy\.random\.seed\b|\bRandomState\b|^\s*import random\b|^\s*from random\b/m],
];

for (const slug of NEW_SLUGS) {
  describe(`AC-G-03 / G-04 / G-05 / G-06 ${slug}`, () => {
    let exercise: Exercise;
    let report: HarnessReport;

    beforeAll(async () => {
      exercise = loadExercise(slug);
      report = await runHarness(slug);
    }, 1_200_000);

    it("exercise file has the M3 keys, tier A and the slug as id", () => {
      expect(exercise.id).toBe(slug);
      expect(exercise.tier).toBe("A");
      for (const name of ENTRY_POINTS[slug]) {
        expect(exercise.entryPoints, name).toContain(name);
      }
    });

    it("hidden tests: at least 8 test functions, no I/O, only seeded default_rng", () => {
      const names = report.referenceRuns.map((r) => r.testNames.length);
      for (const count of names) expect(count).toBeGreaterThanOrEqual(8);
      for (const [label, pattern] of FORBIDDEN_IN_TESTS) {
        expect(pattern.test(exercise.hiddenTests), label).toBe(false);
      }
      if (/random/.test(exercise.hiddenTests)) {
        expect(exercise.hiddenTests).toMatch(/default_rng\s*\(\s*\d+/);
      }
    });

    it("the reference satisfies the contract probe (probe and reference agree)", () => {
      expect(report.referenceProbe).toEqual([]);
    });

    it("AC-G-03: the reference passes 100% of the hidden tests", () => {
      const first = report.referenceRuns[0];
      expect(first?.loaded, first?.error).toBe(true);
      for (const run of report.referenceRuns) {
        expect(failedNames(run)).toEqual([]);
        expect(run.results.length).toBeGreaterThanOrEqual(8);
      }
    });

    it("AC-G-05: three grading runs give identical reports", () => {
      expect(report.referenceRuns.length).toBe(3);
      const shape = (r: HarnessReport["referenceRuns"][number]) =>
        r.results.map((x) => `${x.name}|${x.passed}|${x.message}`);
      const first = shape(at(report.referenceRuns, 0));
      expect(shape(at(report.referenceRuns, 1))).toEqual(first);
      expect(shape(at(report.referenceRuns, 2))).toEqual(first);
    });

    it("AC-G-06: each reference grading finishes within 10,000 ms", () => {
      for (const run of report.referenceRuns) {
        expect(run.durationMs).toBeLessThan(10_000);
      }
    });

    it("the starter code fails the hidden tests", () => {
      const starter = report.starter.hidden;
      const failed = starter.loaded ? failedNames(starter).length : 1;
      expect(failed).toBeGreaterThanOrEqual(1);
    });

    it("AC-G-04: at least 5 shipped mutants, unique ids, Japanese descriptions", () => {
      expect(exercise.mutants.length).toBeGreaterThanOrEqual(5);
      expect(new Set(exercise.mutants.map((m) => m.id)).size).toBe(
        exercise.mutants.length,
      );
      for (const m of exercise.mutants) {
        expect(JAPANESE.test(m.description), m.id).toBe(true);
        expect(m.code).not.toBe(exercise.referenceSolution);
      }
    });

    it("AC-G-04: every shipped mutant imports, is genuinely wrong and is killed", () => {
      expect(report.shipped.length).toBe(exercise.mutants.length);
      for (const m of report.shipped) {
        expect(m.importable, `${m.id} must import`).toBe(true);
        expect(m.probe.length, `${m.id} is equivalent to the reference`).toBeGreaterThan(0);
        expect(failedNames(m.hidden).length, `${m.id} survives`).toBeGreaterThanOrEqual(1);
      }
    });

    it("AC-G-04: author generated genuine mutants are all killed", () => {
      const rows = report.generated.mutants;
      const genuine = rows.filter((m) => m.probeFailed);
      expect(report.generated.evaluated, "mutation sites").toBeGreaterThanOrEqual(10);
      expect(genuine.length, "genuine mutants").toBeGreaterThanOrEqual(5);
      const survivors = genuine.filter(
        (m) => m.hiddenFailed === null || m.hiddenFailed.length === 0,
      );
      expect(
        survivors.map((m) => `${m.id} ${m.desc} :: ${m.probe[0] ?? ""}`),
        "surviving mutants",
      ).toEqual([]);
    });
  });
}
