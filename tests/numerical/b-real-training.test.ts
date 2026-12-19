import { describe, expect, it } from "vitest";
import { z } from "zod";
import { countParams } from "../../src/numerics/gpt";
import {
  at,
  loadFixture,
  m4Schema,
  m5Schema,
  m7Schema,
  repoPath,
  type TrainRecord,
} from "../helpers/b-num-fixtures";
import { runPythonJson } from "../helpers/b-num-python";

const m4 = loadFixture("m4-transformer-gpt", m4Schema);
const m5 = loadFixture("m5-training-bugzoo", m5Schema);
const m7 = loadFixture("m7-scaling-estimation", m7Schema);

function isFiniteList(values: readonly number[]): boolean {
  return values.every((v) => Number.isFinite(v));
}

function differingKeys(
  a: Record<string, unknown>,
  b: Record<string, unknown>,
): string[] {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  return [...keys]
    .filter((k) => JSON.stringify(a[k]) !== JSON.stringify(b[k]))
    .sort();
}

function expectedParamCounts(record: TrainRecord): number[] {
  const c = record.config;
  const total = countParams({
    vocabSize: c.vocabSize,
    contextLength: c.contextLength,
    dModel: c.dModel,
    numLayers: c.numLayers,
    numHeads: c.numHeads,
    dFF: c.dFF,
    tieWeights: c.tieWeights,
    bias: c.bias,
  }).total;
  if (c["layerNorm"] === false) {
    return [total - (2 * c.numLayers + 1) * 2 * c.dModel];
  }
  // a post-LN stack may or may not keep the final layer norm
  if (c["postLn"] === true) return [total, total - 2 * c.dModel];
  return [total];
}

const allRecords: TrainRecord[] = [
  ...m4.ablations,
  m5.bugZoo.baseline,
  ...m5.bugZoo.cases.map((c) => c.record),
  ...m7.scaling.points.map((p) => p.record),
];

describe("AC-T record structure (decision section 4.3)", () => {
  for (const record of allRecords) {
    it(`${record.id}: steps, curve length, finiteness, parameter count`, () => {
      expect(isFiniteList(record.losses)).toBe(true);
      expect(Number.isFinite(record.heldOutLoss)).toBe(true);
      expect(record.steps).toBe(record.config.steps);
      if (record.divergedAtStep === null) {
        expect(record.losses.length).toBe(record.steps);
      } else {
        expect(record.divergedAtStep).toBeGreaterThanOrEqual(1);
        expect(record.divergedAtStep).toBeLessThan(record.steps);
        expect(record.losses.length).toBe(record.divergedAtStep);
      }
      expect(expectedParamCounts(record)).toContain(record.paramCount);
    });
  }
});

describe("AC-M4 ablation records are real, one defect each", () => {
  const baseline = m4.ablations.find((r) => r.id === "baseline");

  it("has exactly the four named records", () => {
    expect(m4.ablations.map((r) => r.id).sort()).toEqual([
      "baseline",
      "no-layernorm",
      "no-residual",
      "post-ln",
    ]);
    expect(baseline).toBeDefined();
  });

  it("baseline uses the standard pre-LN residual block", () => {
    const c = at(m4.ablations.filter((r) => r.id === "baseline"), 0).config;
    expect(c["residual"]).toBe(true);
    expect(c["layerNorm"]).toBe(true);
    expect(c["postLn"]).toBe(false);
  });

  it("step 0 loss of the baseline is ln V within 0.1 and training lowers it", () => {
    const rec = at(m4.ablations.filter((r) => r.id === "baseline"), 0);
    expect(Math.abs(at(rec.losses, 0) - Math.log(rec.config.vocabSize))).toBeLessThan(
      0.1,
    );
    expect(at(rec.losses, rec.losses.length - 1)).toBeLessThan(at(rec.losses, 0));
  });

  const flagFor: Record<string, string> = {
    "no-residual": "residual",
    "no-layernorm": "layerNorm",
    "post-ln": "postLn",
  };
  for (const [id, flag] of Object.entries(flagFor)) {
    it(`${id} differs from the baseline in exactly ${flag}`, () => {
      const base = at(m4.ablations.filter((r) => r.id === "baseline"), 0);
      const rec = at(m4.ablations.filter((r) => r.id === id), 0);
      expect(differingKeys(base.config, rec.config)).toEqual([flag]);
    });
  }
});

describe("AC-M5 Bug Zoo semantics (decision section 4.5)", () => {
  const ids = [
    "lr-too-high",
    "zero-grad-missing",
    "causal-mask-missing",
    "target-shift",
    "softmax-axis",
    "position-missing",
    "train-val-leak",
    "no-warmup",
  ];
  const baseline = m5.bugZoo.baseline;

  it("has exactly the eight cases", () => {
    expect(m5.bugZoo.cases.map((c) => c.id).sort()).toEqual([...ids].sort());
    for (const c of m5.bugZoo.cases) {
      expect(c.bug).toBe(c.id);
      expect(c.record.config["bug"]).toBe(c.id);
    }
  });

  it("baseline is healthy: bug is null, step 0 loss is ln V within 0.1", () => {
    expect(baseline.config["bug"]).toBeNull();
    expect(
      Math.abs(at(baseline.losses, 0) - Math.log(baseline.config.vocabSize)),
    ).toBeLessThan(0.1);
    expect(baseline.reportedMetric).toBeDefined();
    expect(baseline.reportedMetric).toBeCloseTo(baseline.heldOutLoss, 12);
  });

  const forbidden = [
    "seed",
    "steps",
    "vocabSize",
    "dModel",
    "numLayers",
    "numHeads",
    "dFF",
    "batchSize",
  ];
  for (const id of ids) {
    it(`${id}: configuration differs from the baseline only by the defect`, () => {
      const c = at(m5.bugZoo.cases.filter((x) => x.id === id), 0);
      const diff = differingKeys(baseline.config, c.record.config);
      const allowed = new Set(["bug", ...c.defectKeys]);
      for (const key of diff) expect(allowed.has(key), key).toBe(true);
      for (const key of c.defectKeys) {
        expect(forbidden.includes(key), key).toBe(false);
      }
    });

    it(`${id}: correctly evaluated held-out loss is strictly worse`, () => {
      const c = at(m5.bugZoo.cases.filter((x) => x.id === id), 0);
      expect(c.record.heldOutLoss).toBeGreaterThan(baseline.heldOutLoss);
      expect(c.record.reportedMetric).toBeDefined();
    });
  }

  for (const id of ["causal-mask-missing", "train-val-leak"]) {
    it(`${id}: the reported metric looks better than the baseline`, () => {
      const c = at(m5.bugZoo.cases.filter((x) => x.id === id), 0);
      expect(c.record.reportedMetric ?? Number.POSITIVE_INFINITY).toBeLessThan(
        baseline.reportedMetric ?? Number.NEGATIVE_INFINITY,
      );
    });
  }

  for (const id of ["lr-too-high", "no-warmup"]) {
    it(`${id}: the maximum train loss exceeds the baseline's`, () => {
      const c = at(m5.bugZoo.cases.filter((x) => x.id === id), 0);
      expect(Math.max(...c.record.losses)).toBeGreaterThan(
        Math.max(...baseline.losses),
      );
    });
  }
});

describe("AC-M7 scaling points are separate real runs (decision section 4.6)", () => {
  const points = m7.scaling.points;

  it("each point has a distinct size and a countParams matching parameter count", () => {
    expect(new Set(points.map((p) => p.params)).size).toBe(points.length);
    expect(new Set(points.map((p) => p.id)).size).toBe(points.length);
    for (const p of points) {
      expect(p.params).toBe(p.record.paramCount);
      expect(p.heldOutLoss).toBe(p.record.heldOutLoss);
      expect(p.tokens).toBeGreaterThan(0);
    }
  });

  it("points differ only in model size keys", () => {
    const first = at(points, 0).record.config;
    for (const p of points) {
      for (const key of differingKeys(first, p.record.config)) {
        expect(["dModel", "numLayers", "numHeads", "dFF"]).toContain(key);
      }
    }
  });

  it("the named fit columns exist and are positive on every point", () => {
    const { xColumn, yColumn } = m7.scaling.fit;
    for (const p of points) {
      const row: Record<string, unknown> = p;
      const x = z.number().positive().parse(row[xColumn]);
      const y = z.number().positive().parse(row[yColumn]);
      expect(Number.isFinite(x) && Number.isFinite(y)).toBe(true);
    }
  });
});

const replaySchema = z.object({
  replays: z.array(
    z.object({
      fixture: z.string(),
      id: z.string(),
      problems: z.array(z.string()),
    }),
  ),
  grads: z.array(
    z.object({
      fixture: z.string(),
      id: z.string(),
      checked: z.number(),
      worstRatio: z.number(),
      problems: z.array(z.string()),
    }),
  ),
});

describe("AC-T replay and gradient evidence (decision section 4.4)", () => {
  it(
    "replays every stored curve and passes the central difference check",
    async () => {
      const raw = await runPythonJson(
        repoPath("tests", "helpers", "b-num-train-check.py"),
        [repoPath(".")],
        900_000,
      );
      const report = replaySchema.parse(raw);
      expect(report.replays.length).toBe(allRecords.length);
      for (const r of report.replays) {
        expect(r.problems, `${r.fixture}/${r.id}`).toEqual([]);
      }
      expect(report.grads.length).toBeGreaterThanOrEqual(6);
      for (const g of report.grads) {
        expect(g.checked, `${g.fixture}/${g.id}`).toBeGreaterThan(10);
        expect(g.problems, `${g.fixture}/${g.id}`).toEqual([]);
        expect(g.worstRatio).toBeLessThanOrEqual(1);
      }
    },
    900_000,
  );
});
