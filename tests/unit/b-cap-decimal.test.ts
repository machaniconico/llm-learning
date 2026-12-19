// AC-CAP-02 clarification CAP-02a: the divergence boundary is decided on canonical decimals, in exact arithmetic.
// With hi and lo the larger and smaller value, a cause is required if and only if 2 * hi > 3 * lo.
// Canonical decimal means the shortest round-trip Number.prototype.toString output, exponent forms included.
// Contract: .omc/r3-1b/cap-clarification.md and .omc/r3-1b/domain-contracts.md section 3.3 and 3.4.
// The locked cases in b-capstone-schema.test.ts and b-capstone-submit.test.ts are not repeated here.
import "fake-indexeddb/auto";
import { afterEach, describe, expect, it } from "vitest";
import {
  CAPSTONE_DIVERGENCE_LIMIT,
  requiresTrimmedCause,
  validateCapstoneReport,
} from "../../src/domain/assessment/capstone-schema";
import { LearningDatabase } from "../../src/persistence/database";
import { submitCapstone } from "../../src/persistence/capstone";

type Json = Record<string, unknown>;
type Pair = readonly [hi: number, lo: number];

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

function comparison(estimate: number, measurement: number, extra: Json = {}): Json {
  return {
    ...structuredClone(validReport()),
    estimate: { value: estimate, unit: "GiB" },
    measurement: { value: measurement, unit: "GiB" },
    ...extra,
  };
}

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === "object" && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const inner of Object.values(value as Record<string, unknown>)) deepFreeze(inner);
  }
  return value;
}

function hasTrimmedCauseError(result: ReturnType<typeof validateCapstoneReport>): boolean {
  if (result.ok) return false;
  return result.errors.some((e) => /^trimmedCause(?:$|[.[])/.test(e.path));
}

/** Both argument orders for one pair. */
function orders(pair: Pair): (readonly [number, number])[] {
  return [
    [pair[0], pair[1]],
    [pair[1], pair[0]],
  ];
}

// Exactly 1.5 as decimals. Several of these are not 1.5 in IEEE division, which is the point.
const EXACT_ONE_AND_HALF: readonly Pair[] = [
  [1.05, 0.7],
  [0.3, 0.2],
  [0.15, 0.1],
  [0.45, 0.3],
  [2.25, 1.5],
  [4.5, 3],
  [10.5, 7],
  [1050, 700],
  [0.105, 0.07],
  [3e-7, 2e-7],
  [1.05e-10, 7e-11],
  [3e21, 2e21],
  [1.05e21, 7e20],
  [1.5e300, 1e300],
  [1.5e-300, 1e-300],
  [1.5e308, 1e308],
];

// A hair above 1.5 as decimals. A cause is required.
const JUST_ABOVE: readonly Pair[] = [
  [1.0500000000000003, 0.7],
  [1.05000001, 0.7],
  [1.5000000000000002, 1],
  [3.000000000000001, 2],
  [4.50001e-7, 3e-7],
  [3.01e21, 2e21],
  [3.1e21, 2e21],
  [1.51e300, 1e300],
  [1.51e-300, 1e-300],
  [1.7976931348623157e308, 1.1e308],
];

// A hair below 1.5 as decimals. No cause is required.
const JUST_BELOW: readonly Pair[] = [
  [1.0499999999999998, 0.7],
  [1.04999999, 0.7],
  [1.4999999999999998, 1],
  [3, 2.0000000000000004],
  [2.9999, 2],
  [4.49999e-7, 3e-7],
  [2.99e21, 2e21],
  [1.49e300, 1e300],
  [1.49e-300, 1e-300],
];

describe("CAP-02a requiresTrimmedCause: exactly 1.5 as decimals is not a divergence", () => {
  it("the public limit is unchanged", () => {
    expect(CAPSTONE_DIVERGENCE_LIMIT).toBe(1.5);
  });

  it("1.05 against 0.7 needs no cause in either order", () => {
    expect(requiresTrimmedCause(1.05, 0.7)).toBe(false);
    expect(requiresTrimmedCause(0.7, 1.05)).toBe(false);
  });

  for (const pair of EXACT_ONE_AND_HALF) {
    it(`${pair[0]} against ${pair[1]} is exactly 1.5 in either order`, () => {
      for (const [e, m] of orders(pair)) {
        expect(requiresTrimmedCause(e, m), `(${e}, ${m})`).toBe(false);
      }
    });
  }
});

describe("CAP-02a requiresTrimmedCause: a hair above 1.5 is a divergence", () => {
  it("1.0500000000000003 against 0.7 still needs a cause in either order", () => {
    expect(requiresTrimmedCause(1.0500000000000003, 0.7)).toBe(true);
    expect(requiresTrimmedCause(0.7, 1.0500000000000003)).toBe(true);
  });

  it("1.5000000000000002 against 1 still needs a cause in either order", () => {
    expect(requiresTrimmedCause(1.5000000000000002, 1)).toBe(true);
    expect(requiresTrimmedCause(1, 1.5000000000000002)).toBe(true);
  });

  for (const pair of JUST_ABOVE) {
    it(`${pair[0]} against ${pair[1]} is above 1.5 in either order`, () => {
      for (const [e, m] of orders(pair)) {
        expect(requiresTrimmedCause(e, m), `(${e}, ${m})`).toBe(true);
      }
    });
  }
});

describe("CAP-02a requiresTrimmedCause: a hair below 1.5 is not a divergence", () => {
  for (const pair of JUST_BELOW) {
    it(`${pair[0]} against ${pair[1]} is below 1.5 in either order`, () => {
      for (const [e, m] of orders(pair)) {
        expect(requiresTrimmedCause(e, m), `(${e}, ${m})`).toBe(false);
      }
    });
  }
});

describe("CAP-02a exponent scale", () => {
  it("3e21 against 2e21 is exactly 1.5, 3.1e21 against 2e21 is above it", () => {
    expect(requiresTrimmedCause(3e21, 2e21)).toBe(false);
    expect(requiresTrimmedCause(2e21, 3e21)).toBe(false);
    expect(requiresTrimmedCause(3.1e21, 2e21)).toBe(true);
    expect(requiresTrimmedCause(2e21, 3.1e21)).toBe(true);
  });

  it("3e-7 against 2e-7 is exactly 1.5, 3.1e-7 against 2e-7 is above it", () => {
    expect(requiresTrimmedCause(3e-7, 2e-7)).toBe(false);
    expect(requiresTrimmedCause(2e-7, 3e-7)).toBe(false);
    expect(requiresTrimmedCause(3.1e-7, 2e-7)).toBe(true);
    expect(requiresTrimmedCause(2e-7, 3.1e-7)).toBe(true);
  });

  it("values on different decades are compared by their exact decimals", () => {
    expect(requiresTrimmedCause(1.5e21, 1e21)).toBe(false);
    expect(requiresTrimmedCause(1.5e21, 9.9e20)).toBe(true);
    expect(requiresTrimmedCause(1.5e21, 1.1e21)).toBe(false);
    expect(requiresTrimmedCause(1e-7, 1.5e-7)).toBe(false);
    expect(requiresTrimmedCause(1e-7, 1.5000001e-7)).toBe(true);
    expect(requiresTrimmedCause(1e-6, 1.5e-7)).toBe(true);
  });

  it("a value written with an exponent equals the same value written plainly", () => {
    expect(requiresTrimmedCause(1.05e2, 7e1)).toBe(requiresTrimmedCause(105, 70));
    expect(requiresTrimmedCause(1.05e2, 7e1)).toBe(false);
    expect(requiresTrimmedCause(1.05e-1, 7e-2)).toBe(requiresTrimmedCause(0.105, 0.07));
    expect(requiresTrimmedCause(1.05e-1, 7e-2)).toBe(false);
  });
});

describe("CAP-02a invalid numbers are still false and never throw", () => {
  const bad: readonly (readonly [number, number])[] = [
    [0, 1.05],
    [1.05, 0],
    [-1.05, 0.7],
    [1.05, -0.7],
    [-0, 1],
    [Number.NaN, 0.7],
    [1.05, Number.NaN],
    [Number.POSITIVE_INFINITY, 0.7],
    [1.05, Number.POSITIVE_INFINITY],
    [Number.NEGATIVE_INFINITY, 0.7],
    [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY],
    [0, 0],
  ];

  for (const [a, b] of bad) {
    it(`(${String(a)}, ${String(b)}) gives false`, () => {
      expect(() => requiresTrimmedCause(a, b)).not.toThrow();
      expect(requiresTrimmedCause(a, b)).toBe(false);
    });
  }
});

describe("CAP-02a validateCapstoneReport at exactly 1.5 with a blank or absent cause", () => {
  it("1.05 against 0.7 validates with no cause and returns the input", () => {
    const input = comparison(1.05, 0.7);
    const result = validateCapstoneReport(input);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.report).toEqual(input);
  });

  it("0.7 against 1.05 validates with no cause and returns the input", () => {
    const input = comparison(0.7, 1.05);
    const result = validateCapstoneReport(input);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.report).toEqual(input);
  });

  it("1.05 against 0.7 validates with an empty cause and returns the input", () => {
    for (const [e, m] of [[1.05, 0.7], [0.7, 1.05]] as const) {
      const input = comparison(e, m, { trimmedCause: "" });
      const result = validateCapstoneReport(input);
      expect(result.ok, `(${e}, ${m})`).toBe(true);
      if (result.ok) expect(result.report).toEqual(input);
    }
  });

  it("1.05 against 0.7 validates with a whitespace-only cause", () => {
    for (const blank of [" ", "\n \t"]) {
      expect(validateCapstoneReport(comparison(1.05, 0.7, { trimmedCause: blank })).ok).toBe(true);
      expect(validateCapstoneReport(comparison(0.7, 1.05, { trimmedCause: blank })).ok).toBe(true);
    }
  });

  it("1.05 against 0.7 with a real cause still validates and keeps the cause", () => {
    const input = comparison(1.05, 0.7, { trimmedCause: "計測側に前処理が含まれていた" });
    const result = validateCapstoneReport(input);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.report).toEqual(input);
  });

  for (const pair of EXACT_ONE_AND_HALF) {
    it(`${pair[0]} against ${pair[1]} validates without a cause in either order`, () => {
      for (const [e, m] of orders(pair)) {
        const result = validateCapstoneReport(comparison(e, m));
        expect(result.ok, `(${e}, ${m}) ${JSON.stringify(result.ok ? [] : result.errors)}`).toBe(true);
        const blank = validateCapstoneReport(comparison(e, m, { trimmedCause: "" }));
        expect(blank.ok, `(${e}, ${m}) with an empty cause`).toBe(true);
      }
    });
  }

  it("does not mutate a deeply frozen input at the boundary", () => {
    const input = deepFreeze(comparison(1.05, 0.7));
    const before = JSON.stringify(input);
    const result = validateCapstoneReport(input);
    expect(result.ok).toBe(true);
    expect(JSON.stringify(input)).toBe(before);
  });
});

describe("CAP-02a validateCapstoneReport a hair above 1.5 still requires a trimmed cause", () => {
  const cause = "KV キャッシュの padding を見積りに入れていなかった";

  for (const pair of JUST_ABOVE) {
    it(`${pair[0]} against ${pair[1]} is refused without a cause and accepted with one`, () => {
      for (const [e, m] of orders(pair)) {
        const absent = validateCapstoneReport(comparison(e, m));
        expect(absent.ok, `(${e}, ${m}) absent cause`).toBe(false);
        expect(hasTrimmedCauseError(absent), `(${e}, ${m}) ${JSON.stringify(absent.ok ? [] : absent.errors)}`).toBe(true);
        for (const blank of ["", " ", "\n \t"]) {
          const refused = validateCapstoneReport(comparison(e, m, { trimmedCause: blank }));
          expect(refused.ok, `(${e}, ${m}) blank cause ${JSON.stringify(blank)}`).toBe(false);
          expect(hasTrimmedCauseError(refused)).toBe(true);
        }
        const nullCause = validateCapstoneReport(comparison(e, m, { trimmedCause: null }));
        expect(nullCause.ok, `(${e}, ${m}) null cause`).toBe(false);
        expect(validateCapstoneReport(comparison(e, m, { trimmedCause: cause })).ok, `(${e}, ${m}) real cause`).toBe(true);
        expect(validateCapstoneReport(comparison(e, m, { trimmedCause: `  ${cause}  ` })).ok).toBe(true);
      }
    });
  }
});

describe("CAP-02a validateCapstoneReport a hair below 1.5 needs no cause", () => {
  for (const pair of JUST_BELOW) {
    it(`${pair[0]} against ${pair[1]} validates without a cause in either order`, () => {
      for (const [e, m] of orders(pair)) {
        const result = validateCapstoneReport(comparison(e, m));
        expect(result.ok, `(${e}, ${m})`).toBe(true);
      }
    });
  }
});

describe("CAP-02a the schema and requiresTrimmedCause agree on every pair", () => {
  it("a missing cause is refused exactly when requiresTrimmedCause is true", () => {
    const all: Pair[] = [...EXACT_ONE_AND_HALF, ...JUST_ABOVE, ...JUST_BELOW];
    for (const pair of all) {
      for (const [e, m] of orders(pair)) {
        const required = requiresTrimmedCause(e, m);
        const result = validateCapstoneReport(comparison(e, m));
        expect(result.ok, `(${e}, ${m})`).toBe(!required);
        expect(hasTrimmedCauseError(result), `(${e}, ${m}) error path`).toBe(required);
      }
    }
  });
});

describe("CAP-02a submitCapstone stores a report at exactly 1.5 with no cause", () => {
  const opened: LearningDatabase[] = [];
  let counter = 0;

  function freshDb(): LearningDatabase {
    counter += 1;
    const db = new LearningDatabase(`b-cap-decimal-${process.pid}-${counter}-${Math.random().toString(36).slice(2)}`);
    opened.push(db);
    return db;
  }

  afterEach(async () => {
    while (opened.length > 0) {
      const db = opened.pop();
      if (db !== undefined) {
        db.close();
        await db.delete();
      }
    }
  });

  async function rows(db: LearningDatabase): Promise<Json[]> {
    const all: unknown[] = await db.table("capstoneSubmissions").toArray();
    return all.map((row) => {
      if (typeof row !== "object" || row === null) throw new Error("capstoneSubmissions row must be an object");
      return row as Json;
    });
  }

  it("1.05 against 0.7 with no cause stores one row whose report equals the input", async () => {
    const db = freshDb();
    const input = comparison(1.05, 0.7);
    const result = await submitCapstone(db, input, 1_700_000_200_000);
    expect(result.ok).toBe(true);
    const stored = await rows(db);
    expect(stored).toHaveLength(1);
    expect(stored[0]?.["submittedAtMs"]).toBe(1_700_000_200_000);
    expect(stored[0]?.["report"]).toEqual(input);
    if (result.ok) {
      expect(result.report).toEqual(input);
      expect(stored[0]?.["id"]).toBe(result.id);
    }
    expect(validateCapstoneReport(stored[0]?.["report"]).ok, "the stored report passes the schema after a reload").toBe(true);
  });

  it("0.7 against 1.05 with an empty cause stores one row whose report equals the input", async () => {
    const db = freshDb();
    const input = comparison(0.7, 1.05, { trimmedCause: "" });
    const result = await submitCapstone(db, input, 1_700_000_200_000);
    expect(result.ok).toBe(true);
    const stored = await rows(db);
    expect(stored).toHaveLength(1);
    expect(stored[0]?.["report"]).toEqual(input);
    expect(validateCapstoneReport(stored[0]?.["report"]).ok).toBe(true);
  });

  it("3e21 against 2e21 and 3e-7 against 2e-7 store with no cause", async () => {
    for (const [e, m] of [[3e21, 2e21], [2e21, 3e21], [3e-7, 2e-7], [2e-7, 3e-7]] as const) {
      const db = freshDb();
      const input = comparison(e, m);
      const result = await submitCapstone(db, input, 1_700_000_200_000);
      expect(result.ok, `(${e}, ${m})`).toBe(true);
      const stored = await rows(db);
      expect(stored, `(${e}, ${m})`).toHaveLength(1);
      expect(stored[0]?.["report"]).toEqual(input);
    }
  });

  it("1.0500000000000003 against 0.7 with no cause writes nothing and reports the cause", async () => {
    for (const [e, m] of [[1.0500000000000003, 0.7], [0.7, 1.0500000000000003]] as const) {
      const db = freshDb();
      const result = await submitCapstone(db, comparison(e, m), 1_700_000_200_000);
      expect(result.ok, `(${e}, ${m})`).toBe(false);
      if (!result.ok) {
        expect(result.errors.some((error) => /^trimmedCause(?:$|[.[])/.test(error.path)), JSON.stringify(result.errors)).toBe(true);
      }
      expect(await rows(db)).toHaveLength(0);
    }
  });

  it("1.0500000000000003 against 0.7 with a real cause is stored with the cause", async () => {
    const db = freshDb();
    const input = comparison(1.0500000000000003, 0.7, { trimmedCause: "活性化のメモリを数えていなかった" });
    const result = await submitCapstone(db, input, 1_700_000_200_000);
    expect(result.ok).toBe(true);
    const stored = await rows(db);
    expect(stored).toHaveLength(1);
    expect(stored[0]?.["report"]).toEqual(input);
  });

  it("an invalid submission after a boundary submission leaves the stored history untouched", async () => {
    const db = freshDb();
    await submitCapstone(db, comparison(1.05, 0.7), 1_700_000_200_000);
    const before = await rows(db);
    const result = await submitCapstone(db, comparison(1.0500000000000003, 0.7), 1_700_000_300_000);
    expect(result.ok).toBe(false);
    expect(await rows(db)).toEqual(before);
  });
});
