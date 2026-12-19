export interface PredictionLogEntry {
  experimentId: string;
  predictionText: string;
  choice: string;
  predictedAt: number;
  revealedAt: number | null;
}
export type SubmitResult =
  | { ok: true; record: PredictionLogEntry }
  | {
      ok: false;
      reason: "empty_prediction" | "invalid_timestamp" | "already_revealed";
    };
export interface RevealedExperiment<T> {
  result: T;
  predictedAt: number;
  revealedAt: number;
}
export interface PredictionGate<T> {
  submitPrediction(
    experimentId: string,
    predictionText: string,
    choice: string,
    timestampMs: number,
  ): SubmitResult;
  getExperimentResult(experimentId: string): RevealedExperiment<T> | null;
  getLog(): PredictionLogEntry[];
}

export function createPredictionGate<T>({
  resolveResult,
  nowMs,
}: {
  resolveResult: (id: string) => T | undefined;
  nowMs: () => number;
}): PredictionGate<T> {
  const logs = new Map<string, PredictionLogEntry>();
  return {
    submitPrediction(experimentId, predictionText, choice, predictedAt) {
      if (!predictionText.trim())
        return { ok: false, reason: "empty_prediction" };
      if (!Number.isFinite(predictedAt) || predictedAt < 0)
        return { ok: false, reason: "invalid_timestamp" };
      if (logs.get(experimentId)?.revealedAt != null)
        return { ok: false, reason: "already_revealed" };
      const record = {
        experimentId,
        predictionText,
        choice,
        predictedAt,
        revealedAt: null,
      };
      logs.set(experimentId, { ...record });
      return { ok: true, record };
    },
    getExperimentResult(id) {
      const log = logs.get(id);
      if (!log) return null;
      const result = resolveResult(id);
      if (result === undefined) return null;
      log.revealedAt ??= Math.max(log.predictedAt, nowMs());
      return {
        result,
        predictedAt: log.predictedAt,
        revealedAt: log.revealedAt,
      };
    },
    getLog: () => Array.from(logs.values(), (v) => ({ ...v })),
  };
}
