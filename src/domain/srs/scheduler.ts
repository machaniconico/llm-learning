export const SRS_INTERVALS_DAYS = [1, 3, 7, 14, 30, 60, 120] as const;
export const AGAIN_DELAY_MS = 600_000;
export type Rating = "again" | "hard" | "good" | "easy";
export interface SrsCard {
  id: string;
  stage: number; // 0..6
  lapses: number;
  dueAtMs: number;
  lastReviewedAtMs: number | null;
}
export interface ReviewEvent {
  cardId: string;
  rating: Rating;
  reviewedAtMs: number;
  stageBefore: number;
  stageAfter: number;
  dueAtMs: number;
  lapsesAfter: number;
}
export type ReviewResult =
  | { ok: true; card: SrsCard; event: ReviewEvent }
  | { ok: false; reason: "invalid_rating" | "invalid_time" | "invalid_card" };

import { DAY_MS } from "../progress/mastery-fsm";
export const createCard = (id: string, t: number): SrsCard => ({
  id,
  stage: 0,
  lapses: 0,
  dueAtMs: t + DAY_MS,
  lastReviewedAtMs: null,
});
const ratings: Rating[] = ["again", "hard", "good", "easy"];
export const keyToRating = (key: string) =>
  /^[1-4]$/.test(key) ? ratings[Number(key) - 1]! : null;
export const dueCards = (cards: readonly SrsCard[], now: number) =>
  cards
    .filter((c) => c.dueAtMs <= now)
    .sort(
      (a, b) =>
        a.dueAtMs - b.dueAtMs || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
    );
export function reviewCard(
  c: SrsCard,
  rating: Rating,
  t: number,
): ReviewResult {
  if (!ratings.includes(rating)) return { ok: false, reason: "invalid_rating" };
  if (!Number.isFinite(t)) return { ok: false, reason: "invalid_time" };
  if (
    !Number.isInteger(c.stage) ||
    c.stage < 0 ||
    c.stage > 6 ||
    !Number.isInteger(c.lapses) ||
    c.lapses < 0 ||
    !Number.isFinite(c.dueAtMs)
  )
    return { ok: false, reason: "invalid_card" };
  const again = rating === "again",
    stage = again ? 0 : Math.min(6, c.stage + ratings.indexOf(rating) - 1),
    lapses = c.lapses + Number(again),
    dueAtMs =
      t +
      (again
        ? AGAIN_DELAY_MS
        : DAY_MS * (rating === "hard" ? 1 : SRS_INTERVALS_DAYS[stage]!));
  return {
    ok: true,
    card: { ...c, stage, lapses, dueAtMs, lastReviewedAtMs: t },
    event: {
      cardId: c.id,
      rating,
      reviewedAtMs: t,
      stageBefore: c.stage,
      stageAfter: stage,
      dueAtMs,
      lapsesAfter: lapses,
    },
  };
}
