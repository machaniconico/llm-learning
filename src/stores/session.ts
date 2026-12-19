import { LearningDatabase } from "../persistence/database";
import {
  applyLadder,
  consistentProgress,
  isPassedState,
  createMasteryRecord,
  toDotLevel,
  type MasteryRecord,
  type LadderEvidence,
} from "../domain/progress/mastery-fsm";
import { DEBUG_REQUIRED_CORRECT } from "../domain/progress/debug-rung";
import { liveQuery } from "dexie";
import { atom } from "nanostores";
import { dueCards, type SrsCard } from "../domain/srs/scheduler";
import { setSrsDue } from "./learning-store";
export const db: LearningDatabase = new LearningDatabase(),
  moduleId = "M3-ATTN",
  labId = "attention-rope";
export const $progressReady = atom(false);
export type ProgressRow = MasteryRecord & {
  moduleId: string;
  ladder: LadderEvidence;
  updatedAtMs: number;
};
export const $overview = atom<{ rows: ProgressRow[]; start: string }>({
  rows: [],
  start: moduleId,
});
export const $dot = atom(toDotLevel("available"));
export const $progress = atom<
  (MasteryRecord & { ladder: LadderEvidence }) | undefined
>(undefined);
export const empty: LadderEvidence = {
  deriveCompleted: false,
  implementPassRate: 0,
  debugCorrectCount: 0,
  debugTotalCount: 2,
  estimatePassed: false,
  defendWritten: false,
  quizScore: 0,
};
export const $reviewQueue = atom<{ due: SrsCard[]; upcoming: SrsCard[] }>({
  due: [],
  upcoming: [],
});
if (typeof window !== "undefined" && typeof indexedDB === "undefined") {
  $progressReady.set(true);
}
if (typeof indexedDB !== "undefined") {
  liveQuery(async () => ({
    rows: (await db.table<ProgressRow>("moduleProgress").toArray()).map((row) =>
      consistentProgress(row),
    ),
    start: (await db.table("meta").get("diagnostic.start"))?.value ?? moduleId,
  })).subscribe(
    (all) => {
      $overview.set(all);
      const stored = all.rows.find((m) => m.moduleId === moduleId);
      const row = stored && consistentProgress(stored);
      $progress.set(row);
      $dot.set(toDotLevel(row?.state ?? "available"));
      $progressReady.set(true);
    },
    () => $progressReady.set(true),
  );
  let timer: ReturnType<typeof setTimeout>;
  function publish(rows: SrsCard[]) {
    clearTimeout(timer);
    const now = Date.now(),
      due = dueCards(rows, now);
    const future = rows
      .filter((row) => row.dueAtMs > now)
      .sort((a, b) => a.dueAtMs - b.dueAtMs);
    const upcoming = future.filter((row) => row.lastReviewedAtMs === null);
    $reviewQueue.set({ due, upcoming });
    setSrsDue(due.length);
    if (future[0])
      timer = setTimeout(
        () => publish(rows),
        Math.min(86400000, future[0].dueAtMs - now),
      );
  }
  liveQuery(() => db.table<SrsCard>("reviewCards").toArray()).subscribe(
    publish,
  );
}
export const advance = (
  change: Partial<LadderEvidence>,
  id: string = moduleId,
) => saveProgress(db, change, id);
async function saveProgress(
  db: LearningDatabase,
  change: Partial<LadderEvidence>,
  moduleId: string,
): Promise<void> {
  await db.transaction("rw", ["moduleProgress"], async (): Promise<void> => {
    const table = db.table<
        MasteryRecord & {
          moduleId: string;
          ladder: LadderEvidence;
          updatedAtMs: number;
        },
        string
      >("moduleProgress"),
      stored = await table.get(moduleId),
      row = stored && consistentProgress(stored),
      ladder = {
        ...(row?.ladder ?? {
          ...empty,
          debugTotalCount:
            DEBUG_REQUIRED_CORRECT[moduleId] ?? empty.debugTotalCount,
        }),
        ...change,
      },
      updatedAtMs = Date.now();
    // Keep the evidence that earned the pass even if a later practice attempt fails.
    if (row && isPassedState(row.state)) return;
    const { state, enteredAtMs } = applyLadder(
      row ?? createMasteryRecord(true),
      ladder,
      updatedAtMs,
    );
    await table.put({ moduleId, state, enteredAtMs, ladder, updatedAtMs });
  });
}
