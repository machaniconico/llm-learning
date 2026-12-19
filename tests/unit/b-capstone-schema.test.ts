// AC-CAP-01, AC-CAP-02, AC-CAP-03: capstone report schema, exact boundaries.
// Contract: .omc/r3-1b/domain-contracts.md section 3.3.
import { describe, expect, it } from "vitest";
import {
  CAPSTONE_DIVERGENCE_LIMIT,
  requiresTrimmedCause,
  validateCapstoneReport,
} from "../../src/domain/assessment/capstone-schema";

type Json = Record<string, unknown>;

function validReport(): Json {
  return {
    lossCurve: [
      { step: 0, loss: 5.5321 },
      { step: 10, loss: 4.8127 },
      { step: 20, loss: 4.1993 },
    ],
    ablation: {
      experimentId: "m4-ablation-residual",
      predictionText: "残差接続を外すと学習が進みにくくなると予測する",
      choice: "a-greater",
      predictedAt: 1_700_000_000_000,
      revealedAt: 1_700_000_000_500,
    },
    estimate: { value: 2, unit: "GiB" },
    measurement: { value: 2.5, unit: "GiB" },
    assumption: "fp16 で重みと KV キャッシュのみを数える",
    defence: [1, 2, 3, 4, 5].map((n) => ({
      promptId: `defence-${n}`,
      answer: `防衛 ${n} への回答`,
      ratings: [
        { itemId: `rubric-${n}-a`, rating: 2 },
        { itemId: `rubric-${n}-b`, rating: 1 },
      ],
    })),
  };
}

function withOverrides(overrides: Json): Json {
  return { ...structuredClone(validReport()), ...overrides };
}

function withComparison(estimate: number, measurement: number, extra: Json = {}): Json {
  return withOverrides({
    estimate: { value: estimate, unit: "GiB" },
    measurement: { value: measurement, unit: "GiB" },
    ...extra,
  });
}

function hasFieldError(result: ReturnType<typeof validateCapstoneReport>, group: string): boolean {
  if (result.ok) return false;
  const pattern = new RegExp(`^${group}(?:$|[.\\[])`);
  return result.errors.some((e) => pattern.test(e.path));
}

function expectRejected(input: unknown, group: string): void {
  const result = validateCapstoneReport(input);
  expect(result.ok, `expected rejection on ${group}`).toBe(false);
  if (result.ok) return;
  expect(result.errors.length).toBeGreaterThan(0);
  expect(hasFieldError(result, group), `errors: ${JSON.stringify(result.errors)}`).toBe(true);
  for (const error of result.errors) {
    expect(typeof error.path).toBe("string");
    expect(typeof error.message).toBe("string");
    expect(error.message.length).toBeGreaterThan(0);
  }
}

describe("AC-CAP-01 report schema: accepted report", () => {
  it("accepts a complete report and returns it unchanged", () => {
    const input = validReport();
    const result = validateCapstoneReport(input);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.report).toEqual(input);
  });

  it("accepts a frozen input", () => {
    const frozen = Object.freeze(structuredClone(validReport()));
    expect(validateCapstoneReport(frozen).ok).toBe(true);
  });

  it("does not mutate its input", () => {
    const input = validReport();
    const before = JSON.stringify(input);
    validateCapstoneReport(input);
    expect(JSON.stringify(input)).toBe(before);
  });
});

describe("AC-CAP-01 loss curve needs at least 2 finite points", () => {
  it("rejects 0 and 1 points, accepts exactly 2", () => {
    expectRejected(withOverrides({ lossCurve: [] }), "lossCurve");
    expectRejected(withOverrides({ lossCurve: [{ step: 0, loss: 3 }] }), "lossCurve");
    const two = validateCapstoneReport(
      withOverrides({
        lossCurve: [
          { step: 0, loss: 3 },
          { step: 1, loss: 2.9 },
        ],
      }),
    );
    expect(two.ok).toBe(true);
  });

  it("rejects non-finite or non-number step and loss values", () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, "1", null]) {
      expectRejected(
        withOverrides({
          lossCurve: [
            { step: 0, loss: bad },
            { step: 1, loss: 2 },
          ],
        }),
        "lossCurve",
      );
      expectRejected(
        withOverrides({
          lossCurve: [
            { step: 0, loss: 3 },
            { step: bad, loss: 2 },
          ],
        }),
        "lossCurve",
      );
    }
  });

  it("rejects a missing or non-array curve", () => {
    const missing = validReport();
    delete missing["lossCurve"];
    expectRejected(missing, "lossCurve");
    expectRejected(withOverrides({ lossCurve: "0:3,1:2" }), "lossCurve");
    expectRejected(withOverrides({ lossCurve: { step: 0, loss: 3 } }), "lossCurve");
  });
});

describe("AC-CAP-01 prediction-first ablation: predictedAt <= revealedAt", () => {
  function ablation(predictedAt: number, revealedAt: number): Json {
    return {
      experimentId: "m4-ablation-residual",
      predictionText: "予測",
      choice: "a-greater",
      predictedAt,
      revealedAt,
    };
  }

  it("accepts equal and ordered timestamps", () => {
    expect(validateCapstoneReport(withOverrides({ ablation: ablation(1000, 1000) })).ok).toBe(true);
    expect(validateCapstoneReport(withOverrides({ ablation: ablation(1000, 1001) })).ok).toBe(true);
  });

  it("rejects revealedAt one millisecond before predictedAt", () => {
    expectRejected(withOverrides({ ablation: ablation(1001, 1000) }), "ablation");
  });

  it("rejects a missing ablation or missing timestamps", () => {
    const missing = validReport();
    delete missing["ablation"];
    expectRejected(missing, "ablation");
    expectRejected(withOverrides({ ablation: null }), "ablation");
    expectRejected(withOverrides({ ablation: { experimentId: "x", predictionText: "p", choice: "c" } }), "ablation");
  });

  it("rejects non-finite or non-number timestamps", () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, "1000", null]) {
      expectRejected(withOverrides({ ablation: ablation(bad as number, 2000) }), "ablation");
      expectRejected(withOverrides({ ablation: ablation(1000, bad as number) }), "ablation");
    }
  });
});

describe("AC-CAP-01 estimate and measurement: positive, same unit, with an assumption", () => {
  it("rejects zero, negative, non-finite and non-number values for both", () => {
    for (const bad of [0, -1, -0.0001, Number.NaN, Number.POSITIVE_INFINITY, "2", null]) {
      expectRejected(withOverrides({ estimate: { value: bad, unit: "GiB" } }), "estimate");
      expectRejected(withOverrides({ measurement: { value: bad, unit: "GiB" } }), "measurement");
    }
  });

  it("accepts very small and very large positive values", () => {
    expect(validateCapstoneReport(withComparison(1e-12, 1e-12)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(1e18, 1e18)).ok).toBe(true);
  });

  it("rejects different units, including a different spelling of the same quantity", () => {
    const result = validateCapstoneReport(
      withOverrides({ estimate: { value: 2, unit: "GiB" }, measurement: { value: 2, unit: "GB" } }),
    );
    expect(result.ok).toBe(false);
    if (!result.ok) {
      const onUnit = result.errors.some((e) => /^(estimate|measurement)(?:$|[.\[])/.test(e.path));
      expect(onUnit, JSON.stringify(result.errors)).toBe(true);
    }
  });

  it("accepts identical non-GiB units", () => {
    const result = validateCapstoneReport(
      withOverrides({ estimate: { value: 3, unit: "GPU-hours" }, measurement: { value: 3.1, unit: "GPU-hours" } }),
    );
    expect(result.ok).toBe(true);
  });

  it("rejects an empty or whitespace-only assumption", () => {
    for (const bad of ["", " ", "\n\t  ", null]) {
      expectRejected(withOverrides({ assumption: bad }), "assumption");
    }
    const missing = validReport();
    delete missing["assumption"];
    expectRejected(missing, "assumption");
  });

  it("accepts a one-character assumption", () => {
    expect(validateCapstoneReport(withOverrides({ assumption: "a" })).ok).toBe(true);
  });
});

describe("AC-CAP-02 divergence limit: a trimmed cause is required only when r > 1.5", () => {
  it("exposes the limit as 1.5", () => {
    expect(CAPSTONE_DIVERGENCE_LIMIT).toBe(1.5);
  });

  it("requiresTrimmedCause matches the boundary exactly", () => {
    expect(requiresTrimmedCause(3, 2)).toBe(false);
    expect(requiresTrimmedCause(2, 3)).toBe(false);
    expect(requiresTrimmedCause(1.5, 1)).toBe(false);
    expect(requiresTrimmedCause(1, 1.5)).toBe(false);
    expect(requiresTrimmedCause(1.5000000000000002, 1)).toBe(true);
    expect(requiresTrimmedCause(1, 1.5000000000000002)).toBe(true);
    expect(requiresTrimmedCause(1.4999999999999998, 1)).toBe(false);
    expect(requiresTrimmedCause(7, 7)).toBe(false);
    expect(requiresTrimmedCause(10, 1)).toBe(true);
    expect(requiresTrimmedCause(1, 10)).toBe(true);
  });

  it("requiresTrimmedCause returns a boolean for invalid numbers without throwing", () => {
    for (const [a, b] of [[0, 1], [1, 0], [-1, 1], [Number.NaN, 1], [1, Number.POSITIVE_INFINITY], [0, 0]]) {
      expect(() => requiresTrimmedCause(a as number, b as number)).not.toThrow();
      expect(typeof requiresTrimmedCause(a as number, b as number)).toBe("boolean");
    }
  });

  it("exactly 1.5 in either direction is accepted without a cause", () => {
    expect(validateCapstoneReport(withComparison(3, 2)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(2, 3)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(1.5, 1)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(1, 1.5)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(96, 64)).ok).toBe(true);
  });

  it("just above 1.5 in either direction requires a cause", () => {
    expectRejected(withComparison(3.0000001, 2), "trimmedCause");
    expectRejected(withComparison(2, 3.0000001), "trimmedCause");
    expectRejected(withComparison(1.5000000000000002, 1), "trimmedCause");
    expectRejected(withComparison(1, 1.5000000000000002), "trimmedCause");
  });

  it("just below 1.5 does not require a cause", () => {
    expect(validateCapstoneReport(withComparison(2.9999, 2)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(2, 2.9999)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(1.4999999999999998, 1)).ok).toBe(true);
  });

  it("a large divergence requires a cause", () => {
    expectRejected(withComparison(1, 100), "trimmedCause");
    expectRejected(withComparison(100, 1), "trimmedCause");
  });

  it("a blank cause does not satisfy the requirement", () => {
    for (const blank of ["", " ", "\n \t"]) {
      expectRejected(withComparison(1, 4, { trimmedCause: blank }), "trimmedCause");
    }
    expectRejected(withComparison(1, 4, { trimmedCause: null }), "trimmedCause");
  });

  it("a real cause satisfies the requirement in either direction", () => {
    const cause = "KV キャッシュの padding を見積りに入れていなかった";
    const over = validateCapstoneReport(withComparison(1, 4, { trimmedCause: cause }));
    const under = validateCapstoneReport(withComparison(4, 1, { trimmedCause: cause }));
    expect(over.ok).toBe(true);
    expect(under.ok).toBe(true);
  });

  it("a cause that is padded with spaces still counts when it has real text", () => {
    expect(validateCapstoneReport(withComparison(1, 4, { trimmedCause: "  原因あり  " })).ok).toBe(true);
  });

  it("a cause is optional and may be absent or blank when divergence is within the limit", () => {
    expect(validateCapstoneReport(withComparison(2, 2.5)).ok).toBe(true);
    expect(validateCapstoneReport(withComparison(2, 2.5, { trimmedCause: "" })).ok).toBe(true);
  });
});

describe("AC-CAP-03 five defence prompts with per-rubric-item self rating", () => {
  function defence(count: number): Json[] {
    return Array.from({ length: count }, (_, i) => ({
      promptId: `p-${i + 1}`,
      answer: `回答 ${i + 1}`,
      ratings: [{ itemId: `r-${i + 1}`, rating: 1 }],
    }));
  }

  it("accepts exactly five, rejects four and six", () => {
    expect(validateCapstoneReport(withOverrides({ defence: defence(5) })).ok).toBe(true);
    expectRejected(withOverrides({ defence: defence(4) }), "defence");
    expectRejected(withOverrides({ defence: defence(6) }), "defence");
    expectRejected(withOverrides({ defence: defence(0) }), "defence");
  });

  it("rejects a missing or non-array defence", () => {
    const missing = validReport();
    delete missing["defence"];
    expectRejected(missing, "defence");
    expectRejected(withOverrides({ defence: "five" }), "defence");
  });

  it("each prompt needs at least one rubric rating", () => {
    const list = defence(5);
    const target = list[2];
    if (target === undefined) throw new Error("defence list is too short");
    target["ratings"] = [];
    expectRejected(withOverrides({ defence: list }), "defence");
    const missing = defence(5);
    const first = missing[0];
    if (first === undefined) throw new Error("defence list is empty");
    delete first["ratings"];
    expectRejected(withOverrides({ defence: missing }), "defence");
  });

  it("each rating must be a finite number tied to a rubric item id", () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, "2", null]) {
      const list = defence(5);
      const target = list[4];
      if (target === undefined) throw new Error("defence list is too short");
      target["ratings"] = [{ itemId: "r-5", rating: bad }];
      expectRejected(withOverrides({ defence: list }), "defence");
    }
    const noItem = defence(5);
    const first = noItem[0];
    if (first === undefined) throw new Error("defence list is empty");
    first["ratings"] = [{ rating: 1 }];
    expectRejected(withOverrides({ defence: noItem }), "defence");
  });

  it("each prompt id must be distinct", () => {
    const list = defence(5).map((entry) => ({ ...entry, promptId: "same" }));
    expectRejected(withOverrides({ defence: list }), "defence");
  });

  it("multiple rubric items per prompt are accepted", () => {
    const list = defence(5).map((entry, i) => ({
      ...entry,
      ratings: [
        { itemId: `r-${i}-a`, rating: 0 },
        { itemId: `r-${i}-b`, rating: 3 },
        { itemId: `r-${i}-c`, rating: 1.5 },
      ],
    }));
    expect(validateCapstoneReport(withOverrides({ defence: list })).ok).toBe(true);
  });
});

describe("defined results for invalid input: errors, never a throw", () => {
  it("returns field errors for non-object input", () => {
    for (const bad of [null, undefined, 0, 1, "report", true, [], [validReport()], () => 1, Symbol("x")]) {
      expect(() => validateCapstoneReport(bad)).not.toThrow();
      const result = validateCapstoneReport(bad);
      expect(result.ok).toBe(false);
      if (!result.ok) expect(result.errors.length).toBeGreaterThan(0);
    }
  });

  it("an empty object is rejected with an error for every required group", () => {
    const result = validateCapstoneReport({});
    expect(result.ok).toBe(false);
    for (const group of ["lossCurve", "ablation", "estimate", "measurement", "assumption", "defence"]) {
      expect(hasFieldError(result, group), `group ${group}`).toBe(true);
    }
  });

  it("collects several independent violations in a single call", () => {
    const result = validateCapstoneReport(
      withOverrides({
        lossCurve: [],
        assumption: "",
        estimate: { value: -1, unit: "GiB" },
      }),
    );
    expect(result.ok).toBe(false);
    for (const group of ["lossCurve", "assumption", "estimate"]) {
      expect(hasFieldError(result, group), `group ${group}`).toBe(true);
    }
  });

  it("is deterministic", () => {
    const input = withComparison(1, 9);
    expect(validateCapstoneReport(input)).toEqual(validateCapstoneReport(input));
  });
});
