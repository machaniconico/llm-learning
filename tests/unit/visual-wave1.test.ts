import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { shapePipelines } from "../../src/content/diagrams/shape-pipelines";
import { failurePairs } from "../../src/content/diagrams/failure-pairs";
import { course } from "../../src/domain/curriculum/course";
import { trainingBudget, trainingFlops } from "../../src/numerics/cost-models";
import {
  sensitivity,
  referenceRun,
  designPoints,
} from "../../src/numerics/design-comparisons";

it("covers each lesson and inserts diagrams in the correct stages", () => {
  for (const catalog of [shapePipelines, failurePairs])
    expect(Object.keys(catalog)).toEqual(course.map((m) => String(m.number)));
  for (const [key, steps] of Object.entries(shapePipelines)) {
    const n = Number(key),
      mdx = readFileSync(
        "src/content/modules/" + course[n - 1]!.slug + ".mdx",
        "utf8",
      );
    const section = (stage: string) =>
      mdx.split('id="stage-' + stage + '"')[1]!.split("</section>")[0]!;
    expect(section("implement")).toContain(
      "<ShapePipeline client:load module={" + n + "} />\n\n<Exercise",
    );
    const parts = section("break").split(/<Debug\s[^>]*\/>/);
    expect(parts, "M" + n).toHaveLength(2);
    const [before, after] = parts;
    expect(before).not.toMatch(/<(DiagnosticTree|BeforeAfterCard|SpotTheBug)\b/);
    expect(after).toContain(
      "<BeforeAfterCard client:load module={" + n + "}",
    );
    if (n === 5) expect(after).toMatch(/<DiagnosticTree\b/);
    if ([1, 3, 4, 6].includes(n))
      expect(after).toContain("<SpotTheBug client:load module={" + n + "}");
    expect(steps.length).toBeGreaterThan(1);
    for (const step of steps)
      expect(step.every((field) => field.trim().length > 0)).toBe(true);
  }
  for (const { good, bad } of Object.values(failurePairs)) {
    expect(good[1]).not.toEqual(bad[1]);
    expect(good[3]).not.toEqual(bad[3]);
  }
});
it.each(["gpuHours", "wallClockHours", "costUsd"] as const)(
  "recomputes all sensitivities for %s",
  (metric) => {
    const { baseline, rows } = sensitivity(metric);
    expect(baseline).toBe(trainingBudget(referenceRun)[metric]);
    expect(rows.map((r) => r.key).sort()).toEqual([
      "gpuCount",
      "params",
      "pricePerGpuHour",
      "tokens",
      "utilization",
    ]);
    for (const { key, half, double } of rows) {
      for (const factor of [0.5, 2]) {
        const expected = trainingBudget({
          ...referenceRun,
          [key]: referenceRun[key] * factor,
        })[metric];
        expect((factor === 0.5 ? half : double) * baseline).toBeCloseTo(
          expected,
        );
      }
    }
  },
);
it("all plotted points are nondominated in the stated objectives", () => {
  for (const id of [2, 3, 6, 7] as const) {
    const points = designPoints(id);
    for (const [i, p] of points.entries()) {
      if (id === 7)
        expect(trainingFlops(p.x * 1e9, p.y * 1e9)).toBe(
          trainingFlops(referenceRun.params, referenceRun.tokens),
        );
      if (!i) continue;
      const prev = points[i - 1]!;
      expect(p.x).toBeGreaterThan(prev.x);
      expect(id === 7 ? p.y < prev.y : p.y > prev.y).toBe(true);
    }
  }
});
it("uses theme tokens and avoids prohibited UI glyphs", () => {
  const files = [
    "overview/LlmPipelineMap",
    "primitives/ShapePipeline",
    "primitives/BeforeAfterCard",
    "m5/DiagnosticTree",
    "m7/SensitivityTornado",
    "primitives/TradeoffMap",
  ].map((name) => "components/diagrams/" + name + ".tsx");
  for (const file of [
    ...files,
    "content/diagrams/shape-pipelines.ts",
    "content/diagrams/failure-pairs.ts",
    "styles/diagrams.css",
  ]) {
    const source = readFileSync("src/" + file, "utf8");
    expect(source).not.toMatch(
      /\u2014|\bInter\b|\p{Emoji_Presentation}|\p{Extended_Pictographic}|#[a-f0-9]{3,8}\b/iu,
    );
  }
});
