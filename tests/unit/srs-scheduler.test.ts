import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  AGAIN_DELAY_MS,
  SRS_INTERVALS_DAYS,
  createCard,
  dueCards,
  keyToRating,
  reviewCard,
  type Rating,
  type SrsCard,
} from "../../src/domain/srs/scheduler";

const NOW = 1_700_000_000_000;
const DAY = 86_400_000;

function cardAt(stage: number, lapses = 0): SrsCard {
  return { id: "c1", stage, lapses, dueAtMs: NOW, lastReviewedAtMs: null };
}

function review(card: SrsCard, rating: Rating, now = NOW) {
  const out = reviewCard(card, rating, now);
  if (!out.ok) {
    throw new Error(`review failed: ${out.reason}`);
  }
  return out;
}

describe("SRS scheduler: constants and creation", () => {
  it("uses the fixed interval ladder", () => {
    expect([...SRS_INTERVALS_DAYS]).toEqual([1, 3, 7, 14, 30, 60, 120]);
    expect(AGAIN_DELAY_MS).toBe(600_000);
  });

  it("creates a stage 0 card due in one day", () => {
    expect(createCard("q-1", NOW)).toEqual({
      id: "q-1",
      stage: 0,
      lapses: 0,
      dueAtMs: NOW + DAY,
      lastReviewedAtMs: null,
    });
  });
});

describe("SRS scheduler: the four ratings at both ends of the ladder", () => {
  it.each([0, 3, 6])("again resets to stage 0 and adds a lapse (stage %i)", (stage) => {
    const { card } = review(cardAt(stage, 2), "again");
    expect(card.stage).toBe(0);
    expect(card.lapses).toBe(3);
    expect(card.dueAtMs).toBe(NOW + 600_000);
    expect(card.lastReviewedAtMs).toBe(NOW);
  });

  it.each([0, 3, 6])("hard keeps the stage and waits one day (stage %i)", (stage) => {
    const { card } = review(cardAt(stage, 1), "hard");
    expect(card.stage).toBe(stage);
    expect(card.lapses).toBe(1);
    expect(card.dueAtMs).toBe(NOW + DAY);
  });

  it.each([
    [0, 1, 3],
    [1, 2, 7],
    [2, 3, 14],
    [3, 4, 30],
    [4, 5, 60],
    [5, 6, 120],
    [6, 6, 120],
  ])("good moves stage %i to %i with a %i day interval", (from, to, days) => {
    const { card } = review(cardAt(from), "good");
    expect(card.stage).toBe(to);
    expect(card.dueAtMs).toBe(NOW + days * DAY);
    expect(card.lapses).toBe(0);
  });

  it.each([
    [0, 2, 7],
    [1, 3, 14],
    [3, 5, 60],
    [4, 6, 120],
    [5, 6, 120],
    [6, 6, 120],
  ])("easy moves stage %i to %i with a %i day interval", (from, to, days) => {
    const { card } = review(cardAt(from), "easy");
    expect(card.stage).toBe(to);
    expect(card.dueAtMs).toBe(NOW + days * DAY);
  });

  it("records a review event for the reviewEvents table", () => {
    const { event } = review(cardAt(2, 1), "good", NOW + 5);
    expect(event).toEqual({
      cardId: "c1",
      rating: "good",
      reviewedAtMs: NOW + 5,
      stageBefore: 2,
      stageAfter: 3,
      dueAtMs: NOW + 5 + 14 * DAY,
      lapsesAfter: 1,
    });
  });

  it("does not mutate the input card", () => {
    const input = Object.freeze(cardAt(2));
    expect(() => review(input, "easy")).not.toThrow();
    expect(input.stage).toBe(2);
  });
});

describe("SRS scheduler: invalid input yields defined results", () => {
  it("rejects unknown ratings", () => {
    const out = reviewCard(cardAt(1), "perfect" as Rating, NOW);
    expect(out).toEqual({ ok: false, reason: "invalid_rating" });
  });

  it.each([Number.NaN, Number.POSITIVE_INFINITY])(
    "rejects time %s",
    (time) => {
      expect(reviewCard(cardAt(1), "good", time)).toEqual({
        ok: false,
        reason: "invalid_time",
      });
    },
  );

  it.each([
    { ...cardAt(1), stage: -1 },
    { ...cardAt(1), stage: 7 },
    { ...cardAt(1), stage: 1.5 },
    { ...cardAt(1), lapses: -1 },
    { ...cardAt(1), dueAtMs: Number.NaN },
  ])("rejects a malformed card %j", (card) => {
    expect(reviewCard(card, "good", NOW)).toEqual({
      ok: false,
      reason: "invalid_card",
    });
  });
});

describe("SRS scheduler: keys and due lists", () => {
  it("maps keys 1 to 4 to ratings", () => {
    expect(keyToRating("1")).toBe("again");
    expect(keyToRating("2")).toBe("hard");
    expect(keyToRating("3")).toBe("good");
    expect(keyToRating("4")).toBe("easy");
    for (const key of ["0", "5", "a", "", " ", "Enter"]) {
      expect(keyToRating(key)).toBeNull();
    }
  });

  it("lists due cards by due time then id, including the exact due instant", () => {
    const cards: SrsCard[] = [
      { id: "b", stage: 0, lapses: 0, dueAtMs: NOW, lastReviewedAtMs: null },
      { id: "a", stage: 0, lapses: 0, dueAtMs: NOW, lastReviewedAtMs: null },
      { id: "c", stage: 0, lapses: 0, dueAtMs: NOW - 5, lastReviewedAtMs: null },
      { id: "d", stage: 0, lapses: 0, dueAtMs: NOW + 1, lastReviewedAtMs: null },
    ];
    expect(dueCards(cards, NOW).map((c) => c.id)).toEqual(["c", "a", "b"]);
    expect(dueCards(cards, NOW - 6)).toEqual([]);
    expect(dueCards([], NOW)).toEqual([]);
  });
});

describe("SRS scheduler: invariants over random review sequences", () => {
  it("keeps stage in 0..6, counts lapses, and schedules into the future", () => {
    const ratings = fc.constantFrom<Rating>("again", "hard", "good", "easy");
    fc.assert(
      fc.property(fc.array(ratings, { maxLength: 40 }), (sequence) => {
        let card = createCard("p", NOW);
        let clock = NOW;
        let againCount = 0;
        for (const rating of sequence) {
          clock += 3_600_000;
          const out = review(card, rating, clock);
          card = out.card;
          if (rating === "again") {
            againCount += 1;
          }
          expect(card.stage).toBeGreaterThanOrEqual(0);
          expect(card.stage).toBeLessThanOrEqual(6);
          expect(card.dueAtMs).toBeGreaterThan(clock);
        }
        expect(card.lapses).toBe(againCount);
      }),
      { seed: 11, numRuns: 200 },
    );
  });
});
