import type { LearningDatabase } from "./database";
import type { PredictionLogEntry } from "../domain/assessment/prediction-gate";

export type RevealedPrediction = PredictionLogEntry & { revealedAt: number };
export const directions = ["a-greater", "b-greater", "equal"] as const;

function valid(row: PredictionLogEntry): row is RevealedPrediction {
  return (
    typeof row.predictionText === "string" &&
    !!row.predictionText.trim() &&
    directions.some((d) => d === row.choice) &&
    Number.isFinite(row.predictedAt) &&
    row.predictedAt >= 0 &&
    row.revealedAt !== null &&
    Number.isFinite(row.revealedAt) &&
    row.revealedAt >= row.predictedAt
  );
}

// The primary key is the insertion order, even if the device clock changed.
export async function firstPrediction(
  db: LearningDatabase,
  experimentId: string,
): Promise<RevealedPrediction | undefined> {
  const row = await db
    .table<PredictionLogEntry>("predictionLogs")
    .filter(
      (candidate) =>
        candidate.experimentId === experimentId && valid(candidate),
    )
    .first();
  if (!row || !valid(row)) return;
  const { predictionText, choice, predictedAt, revealedAt } = row;
  return { experimentId, predictionText, choice, predictedAt, revealedAt };
}

export function recordPrediction(
  db: LearningDatabase,
  proposal: RevealedPrediction,
) {
  // The read and insert must share a write transaction across all open tabs.
  return db.transaction("rw", "predictionLogs", async () => {
    const first = await firstPrediction(db, proposal.experimentId);
    if (first) return first;
    if (!valid(proposal)) throw Error("予測の入力を確認してください。");
    await db.table("predictionLogs").add(proposal);
    return proposal;
  });
}
