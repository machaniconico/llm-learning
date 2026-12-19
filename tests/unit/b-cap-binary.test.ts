// AC-CAP-02 clarification CAP-02b: the divergence boundary also treats a pair as exactly 1.5 when the
// IEEE-754 values themselves are exactly in ratio 3 to 2, even though their shortest decimals are not.
// Rule: the ratio is exactly 1.5 iff 2 * hi = 3 * lo in the binary values as exact rationals
// (BigInt significand * 2^e) or in the canonical decimals (BigInt digits * 10^e), by integer cross-multiplication.
// A cause is required iff the ratio is not exactly 1.5 and the CAP-02a decimal comparison 2 * hi > 3 * lo holds.
// Contract: .omc/r3-1b/cap-binary.md, .omc/r3-1b/cap-clarification.md, .omc/r3-1b/domain-contracts.md section 3.3 and 3.4.
// Not repeated here: power-of-two lo, the Number.EPSILON neighbour, the plus or minus 30 range, the earlier repro literals.
import { describe, expect, it } from "vitest";
import { requiresTrimmedCause, validateCapstoneReport } from "../../src/domain/assessment/capstone-schema";

type Json = Record<string, unknown>;
type Pair = { readonly lo: number; readonly hi: number; readonly label: string };

// ---------------------------------------------------------------------------------------------
// Test-local oracle. It shares nothing with the application.
// ---------------------------------------------------------------------------------------------

const view = new DataView(new ArrayBuffer(8));

/** Positive finite double as significand * 2^exp, read from the raw bits. */
function binaryParts(x: number): { sig: bigint; exp: number } {
  view.setFloat64(0, x);
  const bits = view.getBigUint64(0);
  const expBits = Number((bits >> 52n) & 0x7ffn);
  const frac = bits & ((1n << 52n) - 1n);
  if (expBits === 0) return { sig: frac, exp: -1074 };
  return { sig: frac | (1n << 52n), exp: expBits - 1075 };
}

/** Positive finite double as digits * 10^exp, read from the shortest round-trip string. */
function decimalParts(x: number): { sig: bigint; exp: number } {
  const text = String(x);
  const match = /^(\d+)(?:\.(\d+))?(?:e([+-]\d+))?$/.exec(text);
  if (match === null) throw new Error(`unexpected canonical decimal ${text}`);
  const whole = match[1] ?? "";
  const fraction = match[2] ?? "";
  const power = match[3] === undefined ? 0 : Number(match[3]);
  return { sig: BigInt(whole + fraction), exp: power - fraction.length };
}

/** Sign of a * base^ea - b * base^eb, by integer arithmetic only. */
function compareScaled(a: bigint, ea: number, b: bigint, eb: number, base: bigint): number {
  const low = Math.min(ea, eb);
  const left = a * base ** BigInt(ea - low);
  const right = b * base ** BigInt(eb - low);
  if (left === right) return 0;
  return left > right ? 1 : -1;
}

/** Sign of 2 * hi - 3 * lo over the exact binary values. */
function binarySign(hi: number, lo: number): number {
  const h = binaryParts(hi);
  const l = binaryParts(lo);
  return compareScaled(2n * h.sig, h.exp, 3n * l.sig, l.exp, 2n);
}

/** Sign of 2 * hi - 3 * lo over the canonical decimals. */
function decimalSign(hi: number, lo: number): number {
  const h = decimalParts(hi);
  const l = decimalParts(lo);
  return compareScaled(2n * h.sig, h.exp, 3n * l.sig, l.exp, 10n);
}

/** CAP-02b: a cause is required iff neither representation is exactly 1.5 and the decimal 2 * hi > 3 * lo. */
function oracleRequires(hi: number, lo: number): boolean {
  if (binarySign(hi, lo) === 0) return false;
  return decimalSign(hi, lo) > 0;
}

/** The next double above a positive finite x. */
function nextUp(x: number): number {
  view.setFloat64(0, x);
  view.setBigUint64(0, view.getBigUint64(0) + 1n);
  return view.getFloat64(0);
}

// ---------------------------------------------------------------------------------------------
// The sweep: lo = k * 2^e for odd k in 3..199 and e in -45..-25, hi = lo * 1.5 (exact in binary).
// Keep the pairs that are binary-equal to 1.5 and decimal-greater than 1.5.
// ---------------------------------------------------------------------------------------------

function sweep(): Pair[] {
  const kept: Pair[] = [];
  for (let k = 3; k <= 199; k += 2) {
    for (let e = -45; e <= -25; e += 1) {
      const lo = k * 2 ** e;
      const hi = lo * 1.5;
      if (binarySign(hi, lo) === 0 && decimalSign(hi, lo) > 0) {
        kept.push({ lo, hi, label: `k=${k} e=${e} lo=${String(lo)} hi=${String(hi)}` });
      }
    }
  }
  return kept;
}

const KEPT = sweep();

// The first eligible pair, k=3 e=-44, verified independently of this file.
const PINNED_LO = 1.7053025658242404e-13;
const PINNED_HI = 2.5579538487363607e-13;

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

function hasTrimmedCauseError(result: ReturnType<typeof validateCapstoneReport>): boolean {
  if (result.ok) return false;
  return result.errors.some((e) => /^trimmedCause(?:$|[.[])/.test(e.path));
}

/** Both argument orders for one pair. */
function orders(hi: number, lo: number): (readonly [number, number])[] {
  return [
    [hi, lo],
    [lo, hi],
  ];
}

/** Collapse a long failure list so one broken rule reads as a count and a few examples. */
function summary(failures: readonly string[]): { count: number; first: readonly string[] } {
  return { count: failures.length, first: failures.slice(0, 5) };
}

const NONE = { count: 0, first: [] as readonly string[] };

describe("CAP-02b test-local oracle", () => {
  it("the sweep finds eligible pairs and includes the independently verified literal pair", () => {
    expect(KEPT.length).toBeGreaterThan(0);
    expect(KEPT.some((p) => p.lo === PINNED_LO && p.hi === PINNED_HI)).toBe(true);
  });

  it("the pinned literals are exactly k=3 e=-44 and its 1.5 multiple in binary", () => {
    expect(PINNED_LO).toBe(3 * 2 ** -44);
    expect(PINNED_HI).toBe(PINNED_LO * 1.5);
    expect(binarySign(PINNED_HI, PINNED_LO)).toBe(0);
  });

  it("the pinned pair is exactly 1.5 in binary but strictly above 1.5 as decimals", () => {
    expect(binarySign(PINNED_HI, PINNED_LO)).toBe(0);
    expect(decimalSign(PINNED_HI, PINNED_LO)).toBeGreaterThan(0);
    expect(oracleRequires(PINNED_HI, PINNED_LO)).toBe(false);
  });

  it("every kept pair is binary-equal, decimal-greater and not required by the oracle", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      if (binarySign(p.hi, p.lo) !== 0) failures.push(`${p.label} not binary-equal`);
      if (decimalSign(p.hi, p.lo) <= 0) failures.push(`${p.label} not decimal-greater`);
      if (oracleRequires(p.hi, p.lo)) failures.push(`${p.label} oracle requires a cause`);
    }
    expect(summary(failures)).toEqual(NONE);
  });

  it("the oracle agrees with the CAP-02a controls", () => {
    expect(oracleRequires(1.05, 0.7)).toBe(false);
    expect(oracleRequires(1.0500000000000003, 0.7)).toBe(true);
    expect(oracleRequires(1.5000000000000002, 1)).toBe(true);
    expect(oracleRequires(3e21, 2e21)).toBe(false);
    expect(oracleRequires(3e-7, 2e-7)).toBe(false);
    expect(oracleRequires(3.1e21, 2e21)).toBe(true);
  });
});

describe("CAP-02b requiresTrimmedCause: binary-exact 1.5 is not a divergence", () => {
  it("the pinned pair needs no cause in either order", () => {
    expect(requiresTrimmedCause(PINNED_HI, PINNED_LO)).toBe(false);
    expect(requiresTrimmedCause(PINNED_LO, PINNED_HI)).toBe(false);
  });

  it("every kept pair needs no cause in either order", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      for (const [e, m] of orders(p.hi, p.lo)) {
        if (requiresTrimmedCause(e, m) !== false) failures.push(`(${String(e)}, ${String(m)}) ${p.label}`);
      }
    }
    expect(summary(failures)).toEqual(NONE);
  });

  it("requiresTrimmedCause never throws on a kept pair", () => {
    for (const p of KEPT) {
      for (const [e, m] of orders(p.hi, p.lo)) {
        expect(() => requiresTrimmedCause(e, m), p.label).not.toThrow();
      }
    }
  });
});

describe("CAP-02b validateCapstoneReport: binary-exact 1.5 with a blank or absent cause validates", () => {
  it("the pinned pair validates with no cause and returns the input, in both orders", () => {
    for (const [e, m] of orders(PINNED_HI, PINNED_LO)) {
      const input = comparison(e, m);
      const result = validateCapstoneReport(input);
      expect(result.ok, `(${String(e)}, ${String(m)}) ${JSON.stringify(result.ok ? [] : result.errors)}`).toBe(true);
      if (result.ok) expect(result.report).toEqual(input);
    }
  });

  it("the pinned pair validates with an empty or whitespace-only cause", () => {
    for (const [e, m] of orders(PINNED_HI, PINNED_LO)) {
      for (const blank of ["", " ", "\n \t"]) {
        const result = validateCapstoneReport(comparison(e, m, { trimmedCause: blank }));
        expect(result.ok, `(${String(e)}, ${String(m)}) cause ${JSON.stringify(blank)}`).toBe(true);
      }
    }
  });

  it("every kept pair validates with no cause in either order and returns the input", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      for (const [e, m] of orders(p.hi, p.lo)) {
        const input = comparison(e, m);
        const result = validateCapstoneReport(input);
        if (!result.ok) {
          failures.push(`(${String(e)}, ${String(m)}) ${p.label} ${JSON.stringify(result.errors)}`);
        } else if (JSON.stringify(result.report) !== JSON.stringify(input)) {
          failures.push(`(${String(e)}, ${String(m)}) ${p.label} report differs from the input`);
        }
      }
    }
    expect(summary(failures)).toEqual(NONE);
  });

  it("every kept pair validates with an empty cause in either order", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      for (const [e, m] of orders(p.hi, p.lo)) {
        const result = validateCapstoneReport(comparison(e, m, { trimmedCause: "" }));
        if (!result.ok) failures.push(`(${String(e)}, ${String(m)}) ${p.label}`);
      }
    }
    expect(summary(failures)).toEqual(NONE);
  });

  it("a kept pair with a real cause still validates and keeps the cause", () => {
    const input = comparison(PINNED_HI, PINNED_LO, { trimmedCause: "計測側に前処理が含まれていた" });
    const result = validateCapstoneReport(input);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.report).toEqual(input);
  });
});

describe("CAP-02b guard: the next double above hi is a divergence", () => {
  const cause = "KV キャッシュの padding を見積りに入れていなかった";

  it("the oracle requires a cause for the next double above every kept hi", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      const above = nextUp(p.hi);
      if (!(above > p.hi)) failures.push(`${p.label} nextUp is not larger`);
      if (!oracleRequires(above, p.lo)) failures.push(`${p.label} oracle does not require for ${String(above)}`);
    }
    expect(summary(failures)).toEqual(NONE);
  });

  it("requiresTrimmedCause is true for the next double above hi in both orders, for every kept pair", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      const above = nextUp(p.hi);
      for (const [e, m] of orders(above, p.lo)) {
        if (requiresTrimmedCause(e, m) !== true) failures.push(`(${String(e)}, ${String(m)}) ${p.label}`);
      }
    }
    expect(summary(failures)).toEqual(NONE);
  });

  it("the pinned pair one double up is refused without a cause and accepted with one", () => {
    const above = nextUp(PINNED_HI);
    for (const [e, m] of orders(above, PINNED_LO)) {
      const absent = validateCapstoneReport(comparison(e, m));
      expect(absent.ok, `(${String(e)}, ${String(m)}) absent cause`).toBe(false);
      expect(hasTrimmedCauseError(absent)).toBe(true);
      for (const blank of ["", " ", "\n \t"]) {
        const refused = validateCapstoneReport(comparison(e, m, { trimmedCause: blank }));
        expect(refused.ok, `(${String(e)}, ${String(m)}) blank cause ${JSON.stringify(blank)}`).toBe(false);
        expect(hasTrimmedCauseError(refused)).toBe(true);
      }
      expect(validateCapstoneReport(comparison(e, m, { trimmedCause: cause })).ok).toBe(true);
    }
  });

  it("every kept pair one double up is refused without a cause in either order", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      const above = nextUp(p.hi);
      for (const [e, m] of orders(above, p.lo)) {
        const result = validateCapstoneReport(comparison(e, m));
        if (result.ok || !hasTrimmedCauseError(result)) failures.push(`(${String(e)}, ${String(m)}) ${p.label}`);
      }
    }
    expect(summary(failures)).toEqual(NONE);
  });
});

describe("CAP-02b the schema and requiresTrimmedCause agree on the kept pairs and their neighbours", () => {
  it("a missing cause is refused exactly when requiresTrimmedCause is true", () => {
    const failures: string[] = [];
    for (const p of KEPT) {
      for (const hi of [p.hi, nextUp(p.hi)]) {
        for (const [e, m] of orders(hi, p.lo)) {
          const required = requiresTrimmedCause(e, m);
          const result = validateCapstoneReport(comparison(e, m));
          if (result.ok === required) failures.push(`(${String(e)}, ${String(m)}) ok=${String(result.ok)} required=${String(required)}`);
          if (hasTrimmedCauseError(result) !== required) failures.push(`(${String(e)}, ${String(m)}) error path`);
        }
      }
    }
    expect(summary(failures)).toEqual(NONE);
  });
});
