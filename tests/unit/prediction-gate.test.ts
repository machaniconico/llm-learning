import { describe, expect, it } from "vitest";
import { createPredictionGate } from "../../src/domain/assessment/prediction-gate";

interface Result {
  loss: number;
}

function makeGate(initialNow = 1_000) {
  const clock = { now: initialNow };
  const results = new Map<string, Result>([
    ["ablate-mask", { loss: 4.2 }],
    ["ablate-scale", { loss: 7.9 }],
  ]);
  const gate = createPredictionGate<Result>({
    resolveResult: (id) => results.get(id),
    nowMs: () => clock.now,
  });
  return { gate, clock };
}

describe("AC-G-09 prediction gate: results stay hidden before a prediction", () => {
  it("returns null before any prediction", () => {
    const { gate } = makeGate();
    expect(gate.getExperimentResult("ablate-mask")).toBeNull();
    expect(gate.getExperimentResult("ablate-scale")).toBeNull();
  });

  it("returns null for unknown experiments even after predicting", () => {
    const { gate } = makeGate();
    gate.submitPrediction("nope", "it breaks", "worse", 1_000);
    expect(gate.getExperimentResult("nope")).toBeNull();
  });

  it("does not leak another experiment's result", () => {
    const { gate } = makeGate();
    const submitted = gate.submitPrediction("ablate-mask", "worse", "a", 1_000);
    expect(submitted.ok).toBe(true);
    expect(gate.getExperimentResult("ablate-scale")).toBeNull();
  });

  it("rejects blank predictions and keeps the result hidden", () => {
    const { gate } = makeGate();
    for (const text of ["", "   ", "\n"]) {
      const out = gate.submitPrediction("ablate-mask", text, "a", 1_000);
      expect(out).toEqual({ ok: false, reason: "empty_prediction" });
    }
    expect(gate.getExperimentResult("ablate-mask")).toBeNull();
    expect(gate.getLog()).toEqual([]);
  });

  it.each([Number.NaN, Number.POSITIVE_INFINITY, -1])(
    "rejects timestamp %s",
    (timestamp) => {
      const { gate } = makeGate();
      const out = gate.submitPrediction("ablate-mask", "worse", "a", timestamp);
      expect(out).toEqual({ ok: false, reason: "invalid_timestamp" });
      expect(gate.getExperimentResult("ablate-mask")).toBeNull();
    },
  );
});

describe("AC-G-09 prediction gate: ordering guarantee", () => {
  it("reveals the result with predictedAt <= revealedAt", () => {
    const { gate, clock } = makeGate();
    gate.submitPrediction("ablate-mask", "loss goes up", "worse", 1_000);
    clock.now = 1_500;
    const revealed = gate.getExperimentResult("ablate-mask");
    expect(revealed).toEqual({
      result: { loss: 4.2 },
      predictedAt: 1_000,
      revealedAt: 1_500,
    });
  });

  it("allows revealing at the same instant", () => {
    const { gate, clock } = makeGate();
    gate.submitPrediction("ablate-mask", "same", "x", 2_000);
    clock.now = 2_000;
    const revealed = gate.getExperimentResult("ablate-mask");
    expect(revealed?.predictedAt).toBe(2_000);
    expect(revealed?.revealedAt).toBe(2_000);
  });

  it("clamps revealedAt when the clock runs backwards", () => {
    const { gate, clock } = makeGate();
    gate.submitPrediction("ablate-mask", "back", "x", 5_000);
    clock.now = 100;
    const revealed = gate.getExperimentResult("ablate-mask");
    expect(revealed?.revealedAt).toBe(5_000);
    expect(
      (revealed?.revealedAt ?? 0) >= (revealed?.predictedAt ?? 1),
    ).toBe(true);
  });

  it("fixes revealedAt at the first reveal", () => {
    const { gate, clock } = makeGate();
    gate.submitPrediction("ablate-mask", "fixed", "x", 1_000);
    clock.now = 1_200;
    const first = gate.getExperimentResult("ablate-mask");
    clock.now = 9_999;
    const second = gate.getExperimentResult("ablate-mask");
    expect(second).toEqual(first);
  });
});

describe("AC-G-09 prediction gate: resubmission and the log", () => {
  it("replaces a prediction made before the reveal", () => {
    const { gate, clock } = makeGate();
    gate.submitPrediction("ablate-mask", "first guess", "a", 1_000);
    gate.submitPrediction("ablate-mask", "second guess", "b", 1_100);
    clock.now = 1_300;
    const revealed = gate.getExperimentResult("ablate-mask");
    expect(revealed?.predictedAt).toBe(1_100);
    const log = gate.getLog();
    expect(log).toHaveLength(1);
    expect(log[0]).toEqual({
      experimentId: "ablate-mask",
      predictionText: "second guess",
      choice: "b",
      predictedAt: 1_100,
      revealedAt: 1_300,
    });
  });

  it("refuses to change a prediction after the reveal", () => {
    const { gate, clock } = makeGate();
    gate.submitPrediction("ablate-mask", "locked in", "a", 1_000);
    clock.now = 1_200;
    gate.getExperimentResult("ablate-mask");
    const out = gate.submitPrediction("ablate-mask", "hindsight", "b", 1_300);
    expect(out).toEqual({ ok: false, reason: "already_revealed" });
    expect(gate.getLog()[0]?.predictionText).toBe("locked in");
  });

  it("logs in submission order with null revealedAt until revealed", () => {
    const { gate, clock } = makeGate();
    gate.submitPrediction("ablate-scale", "p2", "b", 1_000);
    gate.submitPrediction("ablate-mask", "p1", "a", 1_010);
    expect(gate.getLog().map((e) => [e.experimentId, e.revealedAt])).toEqual([
      ["ablate-scale", null],
      ["ablate-mask", null],
    ]);
    clock.now = 2_000;
    gate.getExperimentResult("ablate-mask");
    expect(gate.getLog().map((e) => e.revealedAt)).toEqual([null, 2_000]);
  });

  it("returns a copy of the log", () => {
    const { gate } = makeGate();
    gate.submitPrediction("ablate-mask", "p", "a", 1_000);
    const log = gate.getLog();
    log.length = 0;
    expect(gate.getLog()).toHaveLength(1);
  });

  it("returns the submitted record on success", () => {
    const { gate } = makeGate();
    const out = gate.submitPrediction("ablate-mask", "p", "a", 1_000);
    expect(out).toEqual({
      ok: true,
      record: {
        experimentId: "ablate-mask",
        predictionText: "p",
        choice: "a",
        predictedAt: 1_000,
        revealedAt: null,
      },
    });
  });
});
