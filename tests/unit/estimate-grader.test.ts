import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  gradeEstimate,
  type EstimateInput,
} from "../../src/domain/assessment/estimate-grader";

const base: EstimateInput = {
  answer: 4,
  expected: 4,
  unit: "GiB",
  expectedUnit: "GiB",
  assumption: "B=1, h=32, n=8192, fp16",
};

function grade(patch: Partial<EstimateInput>) {
  return gradeEstimate({ ...base, ...patch });
}

const EXPECTED_VALUES = [1, 4, 1000, 4_294_967_296, 1e-3, 7.3e12];

describe("AC-G-10 estimate grader: tolerance boundaries", () => {
  it("accepts the exact answer", () => {
    const result = grade({});
    expect(result.verdict).toBe("correct");
    expect(result.reason).toBe("ok");
    expect(result.err).not.toBeNull();
    expect(Math.abs(result.err as number)).toBeLessThan(1e-9);
  });

  it.each(EXPECTED_VALUES)(
    "treats expected * 10^(+0.18) and 10^(-0.18) as correct (expected=%s)",
    (expected) => {
      const high = grade({ expected, answer: expected * 10 ** 0.18 });
      const low = grade({ expected, answer: expected * 10 ** -0.18 });
      expect(high.verdict).toBe("correct");
      expect(low.verdict).toBe("correct");
    },
  );

  it.each(EXPECTED_VALUES)(
    "treats expected * 10^(+0.5) and 10^(-0.5) as partial (expected=%s)",
    (expected) => {
      const high = grade({ expected, answer: expected * 10 ** 0.5 });
      const low = grade({ expected, answer: expected * 10 ** -0.5 });
      expect(high.verdict).toBe("partial");
      expect(low.verdict).toBe("partial");
    },
  );

  it("moves to the next verdict just beyond each boundary", () => {
    expect(grade({ answer: 4 * 10 ** 0.1799 }).verdict).toBe("correct");
    expect(grade({ answer: 4 * 10 ** 0.1801 }).verdict).toBe("partial");
    expect(grade({ answer: 4 * 10 ** -0.1801 }).verdict).toBe("partial");
    expect(grade({ answer: 4 * 10 ** 0.4999 }).verdict).toBe("partial");
    expect(grade({ answer: 4 * 10 ** 0.5001 }).verdict).toBe("incorrect");
    expect(grade({ answer: 4 * 10 ** -0.5001 }).verdict).toBe("incorrect");
  });

  it("classifies typical factors", () => {
    expect(grade({ answer: 4 * 1.5 }).verdict).toBe("correct");
    expect(grade({ answer: 4 / 1.5 }).verdict).toBe("correct");
    expect(grade({ answer: 4 * 1.6 }).verdict).toBe("partial");
    expect(grade({ answer: 4 * 2 }).verdict).toBe("partial");
    expect(grade({ answer: 4 * 0.5 }).verdict).toBe("partial");
    expect(grade({ answer: 4 * 10 }).verdict).toBe("incorrect");
    expect(grade({ answer: 4 / 10 }).verdict).toBe("incorrect");
  });

  it("reports err as |log10(answer / expected)|", () => {
    const result = grade({ answer: 8 });
    expect(result.err).toBeCloseTo(Math.log10(2), 9);
    expect(grade({ answer: 2 }).err).toBeCloseTo(Math.log10(2), 9);
  });

  it("ignores any manifest tolerance: the width is fixed at 0.18", () => {
    // 10^0.2 is outside 0.18 even if a caller wished for something looser.
    expect(grade({ answer: 4 * 10 ** 0.2 }).verdict).toBe("partial");
  });
});

describe("AC-G-10 estimate grader: invalid inputs", () => {
  it.each([
    [-1, "non_positive_answer"],
    [-4, "non_positive_answer"],
    [0, "non_positive_answer"],
    [-0, "non_positive_answer"],
    [Number.NaN, "non_finite_answer"],
    [Number.POSITIVE_INFINITY, "non_finite_answer"],
    [Number.NEGATIVE_INFINITY, "non_finite_answer"],
  ])("answer %s is incorrect with reason %s", (answer, reason) => {
    const result = grade({ answer });
    expect(result.verdict).toBe("incorrect");
    expect(result.reason).toBe(reason);
    expect(result.err).toBeNull();
  });

  it.each(["GB", "gib", " GiB", "GiB ", "MiB", "", "GiB/s"])(
    "unit %j is not an exact match for GiB",
    (unit) => {
      const result = grade({ unit });
      expect(result.verdict).toBe("incorrect");
      expect(result.reason).toBe("unit_mismatch");
      expect(result.err).toBeNull();
    },
  );

  it("never converts units even when the magnitude would be right", () => {
    const result = grade({ answer: 4096, unit: "MiB" });
    expect(result.verdict).toBe("incorrect");
    expect(result.reason).toBe("unit_mismatch");
  });

  it.each(["", "   ", "\n\t", "\u3000"])(
    "rejects a blank assumption %j",
    (assumption) => {
      const result = grade({ assumption });
      expect(result.verdict).toBe("rejected");
      expect(result.reason).toBe("assumption_required");
      expect(result.err).toBeNull();
    },
  );

  it("checks the assumption before every other rule", () => {
    expect(grade({ assumption: " ", answer: -3 }).verdict).toBe("rejected");
    expect(grade({ assumption: " ", unit: "GB" }).verdict).toBe("rejected");
    expect(grade({ assumption: " ", answer: Number.NaN }).verdict).toBe(
      "rejected",
    );
  });

  it.each([0, -1, Number.NaN, Number.POSITIVE_INFINITY])(
    "reports an unusable expected value %s without throwing",
    (expected) => {
      const result = grade({ expected });
      expect(result.verdict).toBe("incorrect");
      expect(result.reason).toBe("invalid_expected");
    },
  );

  it("never throws and always returns a defined verdict", () => {
    fc.assert(
      fc.property(
        fc.double({ noNaN: false }),
        fc.double({ noNaN: false }),
        fc.string(),
        fc.string(),
        fc.string(),
        (answer, expected, unit, expectedUnit, assumption) => {
          const result = gradeEstimate({
            answer,
            expected,
            unit,
            expectedUnit,
            assumption,
          });
          expect(["correct", "partial", "incorrect", "rejected"]).toContain(
            result.verdict,
          );
        },
      ),
      { seed: 20261220, numRuns: 300 },
    );
  });

  it("is symmetric: answers a factor f above and below get the same verdict", () => {
    fc.assert(
      fc.property(
        fc.double({ min: 1e-6, max: 1e6, noNaN: true }),
        fc.double({ min: 1, max: 100, noNaN: true }),
        (expected, factor) => {
          const up = grade({ expected, answer: expected * factor });
          const down = grade({ expected, answer: expected / factor });
          expect(up.verdict).toBe(down.verdict);
        },
      ),
      { seed: 7, numRuns: 300 },
    );
  });
});
