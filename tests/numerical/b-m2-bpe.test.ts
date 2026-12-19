import { describe, expect, it } from "vitest";
import { decode, encode, trainBpe } from "../../src/numerics/bpe";
import {
  at,
  loadFixture,
  m2Schema,
  makeRng,
  pick,
  randInt,
} from "../helpers/b-num-fixtures";

const fixture = loadFixture("m2-bpe", m2Schema);
const merges200 = fixture.merges as [number, number][];
const utf8 = new TextEncoder();

// ---- independent, deliberately naive reference implementation -------------

function naiveTrain(text: string, count: number): [number, number][] {
  let seq: number[] = [...utf8.encode(text)];
  const result: [number, number][] = [];
  while (result.length < count && seq.length >= 2) {
    const tally = new Map<string, number>();
    for (let i = 0; i + 1 < seq.length; i += 1) {
      const key = `${at(seq, i)},${at(seq, i + 1)}`;
      tally.set(key, (tally.get(key) ?? 0) + 1);
    }
    let bestKey = "";
    let bestCount = -1;
    let bestL = 0;
    let bestR = 0;
    for (const [key, n] of tally) {
      const [l, r] = key.split(",").map(Number) as [number, number];
      const better =
        n > bestCount ||
        (n === bestCount && (l < bestL || (l === bestL && r < bestR)));
      if (better) {
        bestKey = key;
        bestCount = n;
        bestL = l;
        bestR = r;
      }
    }
    if (bestKey === "") break;
    const id = 256 + result.length;
    result.push([bestL, bestR]);
    const next: number[] = [];
    let i = 0;
    while (i < seq.length) {
      if (i + 1 < seq.length && seq[i] === bestL && seq[i + 1] === bestR) {
        next.push(id);
        i += 2;
      } else {
        next.push(at(seq, i));
        i += 1;
      }
    }
    seq = next;
  }
  return result;
}

function naiveEncode(text: string, merges: [number, number][]): number[] {
  let seq: number[] = [...utf8.encode(text)];
  merges.forEach(([l, r], rank) => {
    const next: number[] = [];
    let i = 0;
    while (i < seq.length) {
      if (i + 1 < seq.length && seq[i] === l && seq[i + 1] === r) {
        next.push(256 + rank);
        i += 2;
      } else {
        next.push(at(seq, i));
        i += 1;
      }
    }
    seq = next;
  });
  return seq;
}

// ---- seeded text generator, code points only (no literal emoji) -----------

const RANGES: [number, number][] = [
  [0x20, 0x7e],
  [0x3041, 0x3096],
  [0x30a1, 0x30f6],
  [0x4e00, 0x4fff],
  [0x1f300, 0x1f64f],
  [0x0300, 0x036f],
  [0x0a, 0x0a],
];

function randomText(rng: () => number, maxLen: number): string {
  const len = randInt(rng, 0, maxLen);
  let out = "";
  for (let i = 0; i < len; i += 1) {
    const [lo, hi] = pick(rng, RANGES);
    out += String.fromCodePoint(randInt(rng, lo, hi));
  }
  return out;
}

describe("AC-M2-01 byte level base vocabulary and exact round trip", () => {
  it("without merges the ids are the UTF-8 bytes", () => {
    expect(encode("A", [])).toEqual([65]);
    const jp = String.fromCodePoint(0x3042);
    expect(encode(jp, [])).toEqual([0xe3, 0x81, 0x82]);
    expect(decode([0xe3, 0x81, 0x82], [])).toBe(jp);
  });

  it("round trips 1,000 seeded UTF-8 strings with the fixture merges", () => {
    const rng = makeRng(20261220);
    for (let i = 0; i < 1000; i += 1) {
      const text = randomText(rng, 40);
      const ids = encode(text, merges200);
      expect(decode(ids, merges200), `case ${i}`).toBe(text);
      expect(ids.every((v) => v >= 0 && v < 256 + merges200.length)).toBe(true);
    }
  });

  it("round trips 1,000 seeded strings with merges trained on other text", () => {
    const rng = makeRng(77);
    const trainingText = randomText(rng, 400) + randomText(rng, 400);
    const merges = trainBpe(trainingText.repeat(2), 60);
    for (let i = 0; i < 1000; i += 1) {
      const text = randomText(rng, 30);
      expect(decode(encode(text, merges), merges), `case ${i}`).toBe(text);
    }
  });

  it("round trips combining marks, ZWJ-style joins and the empty string", () => {
    const samples = [
      "",
      `e${String.fromCodePoint(0x301)}`,
      `${String.fromCodePoint(0x1f468)}${String.fromCodePoint(0x200d)}${String.fromCodePoint(0x1f4bb)}`,
      "\n\n\t ",
      String.fromCodePoint(0x1f600).repeat(5),
    ];
    for (const s of samples) {
      expect(decode(encode(s, merges200), merges200)).toBe(s);
    }
  });
});

describe("AC-M2-02 training: fixture and independent reference", () => {
  it("the fixture holds exactly 200 merges", () => {
    expect(fixture.merges.length).toBe(200);
  });

  it("the first 200 merges on the fixed corpus equal the fixture exactly", () => {
    expect(trainBpe(fixture.corpus, 200)).toEqual(merges200);
  });

  it("the independent naive implementation agrees with the fixture", () => {
    expect(naiveTrain(fixture.corpus, 200)).toEqual(merges200);
  });

  it("matches the naive implementation on 30 seeded small corpora", () => {
    const rng = makeRng(4242);
    for (let i = 0; i < 30; i += 1) {
      const text = randomText(rng, 120);
      const count = randInt(rng, 1, 15);
      expect(trainBpe(text, count), `corpus ${i}`).toEqual(
        naiveTrain(text, count),
      );
    }
  });

  it("breaks ties with the smallest (left, right) pair", () => {
    expect(trainBpe("abcd", 1)).toEqual([[97, 98]]);
    expect(trainBpe("dcba", 1)).toEqual([[98, 97]]);
    expect(trainBpe("aaabdaaabac", 3)).toEqual([
      [97, 97],
      [97, 98],
      [256, 257],
    ]);
  });

  it("counts overlapping pairs and merges non-overlapping occurrences", () => {
    expect(trainBpe("aaaa", 2)).toEqual([
      [97, 97],
      [256, 256],
    ]);
    expect(encode("aaa", [[97, 97]])).toEqual([256, 97]);
  });

  it("stops when fewer than two symbols remain and rejects bad counts", () => {
    expect(trainBpe("ab", 5)).toEqual([[97, 98]]);
    expect(trainBpe("", 3)).toEqual([]);
    expect(trainBpe("a", 3)).toEqual([]);
    expect(trainBpe("abab", 0)).toEqual([]);
    expect(() => trainBpe("abab", -1)).toThrow(RangeError);
    expect(() => trainBpe("abab", 1.5)).toThrow(RangeError);
  });

  it("learns a merge for pairs that occur only once when count demands it", () => {
    expect(trainBpe("abcd", 3)).toEqual([
      [97, 98],
      [99, 100],
      [256, 257],
    ]);
  });
});

describe("AC-M2-03 encode applies merges in rank order", () => {
  it("equals the 50 fixed fixture encodes exactly", () => {
    expect(fixture.encodeCases.length).toBe(50);
    for (const c of fixture.encodeCases) {
      expect(encode(c.text, merges200), c.id).toEqual(c.ids);
    }
  });

  it("agrees with the independent encoder on seeded text", () => {
    const rng = makeRng(99);
    for (let i = 0; i < 200; i += 1) {
      const text = randomText(rng, 60);
      expect(encode(text, merges200), `case ${i}`).toEqual(
        naiveEncode(text, merges200),
      );
    }
  });

  it("prefers the lower rank even when another pair appears first", () => {
    expect(
      encode("abc", [
        [98, 99],
        [97, 98],
      ]),
    ).toEqual([97, 256]);
    expect(
      encode("aab", [
        [97, 98],
        [97, 256],
      ]),
    ).toEqual([257]);
  });

  it("expands merged ids recursively when decoding", () => {
    const merges: [number, number][] = [
      [104, 105],
      [256, 33],
    ];
    expect(decode([257], merges)).toBe("hi!");
    expect(decode([257, 104], merges)).toBe("hi!h");
  });

  it("rejects ids outside the vocabulary", () => {
    expect(() => decode([256], [])).toThrow(RangeError);
    expect(() => decode([-1], [])).toThrow(RangeError);
    expect(() => decode([1.5], [])).toThrow(RangeError);
    expect(() => decode([257], [[104, 105]])).toThrow(RangeError);
  });

  it("decodes a truncated UTF-8 sequence without throwing", () => {
    expect(() => decode([0xe3], [])).not.toThrow();
  });
});

describe("AC-M2-04 stepper numbers: vocabulary size and bytes per token", () => {
  it("the curve entries equal encode and the byte length", () => {
    const bytes = utf8.encode(fixture.corpus).length;
    expect(fixture.curve.map((c) => c.merges)).toEqual(
      expect.arrayContaining([0, 10, 50, 100, 200]),
    );
    for (const row of fixture.curve) {
      const ids = encode(fixture.corpus, merges200.slice(0, row.merges));
      expect(ids.length, `merges ${row.merges}`).toBe(row.tokenCount);
      expect(Math.abs(bytes / ids.length - row.bytesPerToken)).toBeLessThan(
        1e-12,
      );
    }
    const first = at(fixture.curve, 0);
    expect(first.merges).toBe(0);
    expect(first.tokenCount).toBe(bytes);
    expect(first.bytesPerToken).toBe(1);
  });

  it("the vocabulary is 256 plus the merges and bytes per token never drops", () => {
    let previous = 0;
    for (const row of fixture.curve) {
      expect(row.bytesPerToken).toBeGreaterThanOrEqual(previous);
      previous = row.bytesPerToken;
    }
    const maxId = Math.max(...encode(fixture.corpus, merges200));
    expect(maxId).toBeLessThan(256 + 200);
  });
});

describe("AC-M2-05 estimates: tokens per character before merges", () => {
  it("Japanese kana and kanji cost 3 tokens per character before merges", () => {
    const rng = makeRng(31);
    for (let i = 0; i < 50; i += 1) {
      const chars = randInt(rng, 1, 30);
      let text = "";
      for (let j = 0; j < chars; j += 1) {
        const [lo, hi] = pick(rng, [
          [0x3041, 0x3096],
          [0x4e00, 0x4fff],
        ] as const);
        text += String.fromCodePoint(randInt(rng, lo, hi));
      }
      expect(encode(text, []).length).toBe(3 * chars);
    }
  });
});
