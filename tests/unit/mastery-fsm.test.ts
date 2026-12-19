import { describe, expect, it } from "vitest";
import {
  DAY_MS,
  applyDelayedTest,
  applyLadder,
  createMasteryRecord,
  evaluateLadder,
  startModule,
  syncAvailability,
  toDotLevel,
  type LadderEvidence,
  type MasteryRecord,
  type MasteryState,
} from "../../src/domain/progress/mastery-fsm";

const T0 = 1_700_000_000_000;

const FULL: LadderEvidence = {
  deriveCompleted: true,
  implementPassRate: 1,
  debugCorrectCount: 4,
  debugTotalCount: 4,
  estimatePassed: true,
  defendWritten: true,
  quizScore: 0.8,
};

function record(
  state: MasteryState,
  enteredAtMs: number | null = null,
): MasteryRecord {
  return Object.freeze({ state, enteredAtMs });
}

describe("AC-G-08 mastery FSM: construction and availability", () => {
  it("creates available or locked records with no timestamp", () => {
    expect(createMasteryRecord(true)).toEqual({
      state: "available",
      enteredAtMs: null,
    });
    expect(createMasteryRecord(false)).toEqual({
      state: "locked",
      enteredAtMs: null,
    });
  });

  it("syncAvailability only toggles locked and available", () => {
    expect(syncAvailability(record("locked"), true).state).toBe("available");
    expect(syncAvailability(record("available"), false).state).toBe("locked");
    expect(syncAvailability(record("locked"), false).state).toBe("locked");
    for (const state of [
      "in_progress",
      "passed",
      "retained",
      "mastered",
    ] as const) {
      const input = record(state, T0);
      expect(syncAvailability(input, false)).toEqual(input);
      expect(syncAvailability(input, true)).toEqual(input);
    }
  });

  it("locked is advisory: starting a locked module is allowed", () => {
    expect(startModule(record("locked"), T0).state).toBe("in_progress");
    expect(startModule(record("available"), T0).state).toBe("in_progress");
  });

  it("startModule leaves later states untouched", () => {
    for (const state of [
      "in_progress",
      "passed",
      "retained",
      "mastered",
    ] as const) {
      const input = record(state, T0);
      expect(startModule(input, T0 + 5)).toEqual(input);
    }
  });
});

describe("AC-G-08 mastery FSM: ladder evaluation", () => {
  it("passes only when all six conditions hold", () => {
    expect(evaluateLadder(FULL)).toEqual({ passed: true, missing: [] });
  });

  it.each([
    ["derive", { deriveCompleted: false }],
    ["implement", { implementPassRate: 0.99 }],
    ["implement", { implementPassRate: 0 }],
    ["debug", { debugCorrectCount: 3 }],
    ["debug", { debugCorrectCount: 0, debugTotalCount: 0 }],
    ["estimate", { estimatePassed: false }],
    ["defend", { defendWritten: false }],
    ["quiz", { quizScore: 0.79 }],
    ["quiz", { quizScore: 0 }],
  ] as const)("reports %s missing for %j", (stage, patch) => {
    const result = evaluateLadder({ ...FULL, ...patch });
    expect(result.passed).toBe(false);
    expect(result.missing).toEqual([stage]);
  });

  it("accepts the exact quiz and implement thresholds", () => {
    expect(evaluateLadder({ ...FULL, quizScore: 0.8 }).passed).toBe(true);
    expect(evaluateLadder({ ...FULL, quizScore: 1 }).passed).toBe(true);
    expect(evaluateLadder({ ...FULL, implementPassRate: 1 }).passed).toBe(true);
  });

  it("requires every debug case to be correct (all-correct only)", () => {
    expect(
      evaluateLadder({ ...FULL, debugCorrectCount: 4, debugTotalCount: 5 })
        .passed,
    ).toBe(false);
    expect(
      evaluateLadder({ ...FULL, debugCorrectCount: 1, debugTotalCount: 1 })
        .passed,
    ).toBe(true);
  });

  it("lists every missing stage in ladder order", () => {
    const result = evaluateLadder({
      deriveCompleted: false,
      implementPassRate: 0.5,
      debugCorrectCount: 0,
      debugTotalCount: 3,
      estimatePassed: false,
      defendWritten: false,
      quizScore: 0.1,
    });
    expect(result.missing).toEqual([
      "derive",
      "implement",
      "debug",
      "estimate",
      "defend",
      "quiz",
    ]);
  });
});

describe("AC-G-08 mastery FSM: applyLadder", () => {
  it("promotes to passed and stamps the time", () => {
    for (const state of ["locked", "available", "in_progress"] as const) {
      expect(applyLadder(record(state), FULL, T0)).toEqual({
        state: "passed",
        enteredAtMs: T0,
      });
    }
  });

  it("stays in progress while evidence is incomplete", () => {
    for (const state of ["locked", "available", "in_progress"] as const) {
      expect(
        applyLadder(record(state), { ...FULL, quizScore: 0.5 }, T0),
      ).toEqual({ state: "in_progress", enteredAtMs: null });
    }
  });

  it("does not touch records that already passed", () => {
    for (const state of ["passed", "retained", "mastered"] as const) {
      const input = record(state, T0 - DAY_MS);
      expect(applyLadder(input, FULL, T0)).toEqual(input);
      expect(applyLadder(input, { ...FULL, quizScore: 0 }, T0)).toEqual(input);
    }
  });
});

describe("AC-G-08 mastery FSM: 7 day delayed test (passed -> retained)", () => {
  const passed = record("passed", T0);

  it("is too early 1 ms before 7 days, for both results", () => {
    for (const ok of [true, false]) {
      const out = applyDelayedTest(passed, { passed: ok }, T0 + 7 * DAY_MS - 1);
      expect(out.outcome).toBe("too_early");
      expect(out.record).toEqual(passed);
    }
  });

  it("promotes exactly at 7 days when the retest passes", () => {
    const now = T0 + 7 * DAY_MS;
    const out = applyDelayedTest(passed, { passed: true }, now);
    expect(out.outcome).toBe("promoted");
    expect(out.record).toEqual({ state: "retained", enteredAtMs: now });
  });

  it("promotes 1 ms after 7 days and long after", () => {
    for (const offset of [7 * DAY_MS + 1, 20 * DAY_MS, 400 * DAY_MS]) {
      const out = applyDelayedTest(passed, { passed: true }, T0 + offset);
      expect(out.record.state).toBe("retained");
    }
  });

  it("stays passed (clock unchanged) when the due retest fails", () => {
    const out = applyDelayedTest(passed, { passed: false }, T0 + 7 * DAY_MS);
    expect(out.outcome).toBe("kept");
    expect(out.record).toEqual({ state: "passed", enteredAtMs: T0 });
  });
});

describe("AC-G-08 mastery FSM: 30 day delayed test (retained -> mastered)", () => {
  const R = T0 + 8 * DAY_MS;
  const retained = record("retained", R);

  it("is too early 1 ms before 30 days, including at the 7 day mark", () => {
    for (const ok of [true, false]) {
      for (const offset of [7 * DAY_MS, 30 * DAY_MS - 1]) {
        const out = applyDelayedTest(retained, { passed: ok }, R + offset);
        expect(out.outcome).toBe("too_early");
        expect(out.record).toEqual(retained);
      }
    }
  });

  it("promotes exactly at 30 days when the retest passes", () => {
    const now = R + 30 * DAY_MS;
    const out = applyDelayedTest(retained, { passed: true }, now);
    expect(out.outcome).toBe("promoted");
    expect(out.record).toEqual({ state: "mastered", enteredAtMs: now });
  });

  it("demotes to passed and restarts the clock when the due retest fails", () => {
    const now = R + 30 * DAY_MS;
    const out = applyDelayedTest(retained, { passed: false }, now);
    expect(out.outcome).toBe("demoted");
    expect(out.record).toEqual({ state: "passed", enteredAtMs: now });
  });
});

describe("AC-G-08 mastery FSM: mastered retests", () => {
  const M = T0 + 40 * DAY_MS;
  const mastered = record("mastered", M);

  it("is too early 1 ms before the 30 day retest", () => {
    const out = applyDelayedTest(mastered, { passed: false }, M + 30 * DAY_MS - 1);
    expect(out.outcome).toBe("too_early");
    expect(out.record).toEqual(mastered);
  });

  it("stays mastered and renews the clock on a due pass", () => {
    const now = M + 30 * DAY_MS;
    const out = applyDelayedTest(mastered, { passed: true }, now);
    expect(out.outcome).toBe("kept");
    expect(out.record).toEqual({ state: "mastered", enteredAtMs: now });
  });

  it("demotes to passed on a due failure", () => {
    const now = M + 30 * DAY_MS;
    const out = applyDelayedTest(mastered, { passed: false }, now);
    expect(out.outcome).toBe("demoted");
    expect(out.record).toEqual({ state: "passed", enteredAtMs: now });
  });
});

describe("AC-G-08 mastery FSM: guards", () => {
  it.each(["locked", "available", "in_progress"] as const)(
    "delayed tests do not apply to %s",
    (state) => {
      const input = record(state);
      const out = applyDelayedTest(input, { passed: true }, T0 + 99 * DAY_MS);
      expect(out.outcome).toBe("not_applicable");
      expect(out.record).toEqual(input);
    },
  );

  it.each([Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY])(
    "rejects a non-finite clock value (%s) without changing state",
    (now) => {
      const input = record("passed", T0);
      const out = applyDelayedTest(input, { passed: true }, now);
      expect(out.outcome).toBe("invalid_input");
      expect(out.record).toEqual(input);
    },
  );

  it("treats a clock that went backwards as too early", () => {
    const input = record("passed", T0);
    const out = applyDelayedTest(input, { passed: true }, T0 - DAY_MS);
    expect(out.outcome).toBe("too_early");
    expect(out.record).toEqual(input);
  });

  it("never mutates frozen inputs", () => {
    const input = record("passed", T0);
    expect(() =>
      applyDelayedTest(input, { passed: true }, T0 + 8 * DAY_MS),
    ).not.toThrow();
    expect(input).toEqual({ state: "passed", enteredAtMs: T0 });
  });
});

describe("AC-G-08 mastery FSM: full lifecycle with an injected clock", () => {
  it("walks available to mastered, demotes, and requires a fresh 7 days", () => {
    let now = T0;
    let rec = createMasteryRecord(true);
    rec = startModule(rec, now);
    expect(rec.state).toBe("in_progress");

    now += DAY_MS;
    rec = applyLadder(rec, FULL, now);
    expect(rec).toEqual({ state: "passed", enteredAtMs: now });

    now += 7 * DAY_MS;
    rec = applyDelayedTest(rec, { passed: true }, now).record;
    expect(rec.state).toBe("retained");

    now += 30 * DAY_MS;
    rec = applyDelayedTest(rec, { passed: true }, now).record;
    expect(rec.state).toBe("mastered");

    now += 30 * DAY_MS;
    const demoted = applyDelayedTest(rec, { passed: false }, now);
    expect(demoted.outcome).toBe("demoted");
    rec = demoted.record;
    expect(rec).toEqual({ state: "passed", enteredAtMs: now });

    expect(
      applyDelayedTest(rec, { passed: true }, now + 7 * DAY_MS - 1).outcome,
    ).toBe("too_early");
    expect(
      applyDelayedTest(rec, { passed: true }, now + 7 * DAY_MS).record.state,
    ).toBe("retained");
  });
});

describe("AC-G-08 mastery FSM: dot levels", () => {
  it.each([
    ["locked", "not-started"],
    ["available", "not-started"],
    ["in_progress", "in-progress"],
    ["passed", "passed"],
    ["retained", "retained"],
    ["mastered", "retained"],
  ] as const)("maps %s to %s", (state, dot) => {
    expect(toDotLevel(state)).toBe(dot);
  });
});
