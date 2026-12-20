import { expect, it } from "vitest";
import { trainBpe, traceBpeStep, encode, decode } from "../../src/numerics/bpe";

it("replays both abab merges and reverses them", () => {
  const first = traceBpeStep("abab")!,
    second = traceBpeStep("abab", 1)!;
  expect(first.frequencies).toEqual(
    new Map([
      ["97,98", 2],
      ["98,97", 1],
    ]),
  );
  expect(first.positions).toEqual([0, 2]);
  expect(first.after).toEqual([256, 256]);
  expect(second.before).toEqual(first.after);
  expect(second.positions).toEqual([0]);
  expect([
    first.vocabBefore,
    first.vocabAfter,
    second.vocabBefore,
    second.vocabAfter,
  ]).toEqual([256, 257, 257, 258]);
  const merges = [first.pair, second.pair];
  expect(merges).toEqual([
    [97, 98],
    [256, 256],
  ]);
  expect(merges).toEqual(trainBpe("abab", 2));
  expect(second.after).toEqual([257]);
  expect(second.after).toEqual(encode("abab", merges));
  expect(decode(second.after, merges)).toBe("abab");
  expect(traceBpeStep("abab", 2)).toBeNull();
});
it("counts overlapping occurrences but replaces disjoint pairs from the left", () => {
  const trace = traceBpeStep("aaa")!;
  expect(trace.frequencies.get("97,97")).toBe(2);
  expect(trace.positions).toEqual([0]);
  expect(traceBpeStep("bab")!.pair).toEqual([97, 98]);
});
