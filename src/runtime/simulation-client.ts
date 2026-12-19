export interface WorkerLike {
  postMessage(message: unknown): void;
  terminate(): void;
  addEventListener(
    type: "message" | "error",
    listener: (event: any) => void,
  ): void;
}
export type SimulationOutcome =
  | { status: "ok"; response: SimulationResponse }
  | { status: "stale" }
  | { status: "timeout" }
  | {
      status: "rejected";
      code: "RESOURCE_LIMIT" | "WORKER_ERROR" | "INVALID_MESSAGE";
    };

import {
  createLatestGate,
  simulationRequestSchema,
  simulationResponseSchema,
  type SimulationRequest,
  type SimulationResponse,
} from "./protocol";
import {
  SIM_TIMEOUT_MS,
  checkSimulationWork,
  estimateWorkBytes,
} from "./resource-budget";
type Input<T> = T extends unknown ? Omit<T, "requestId"> : never;
export function createSimulationClient({
  createWorker,
  timeoutMs = SIM_TIMEOUT_MS,
}: {
  createWorker: () => WorkerLike;
  timeoutMs?: number;
}) {
  const gate = createLatestGate();
  let worker: WorkerLike | undefined,
    finish: ((o: SimulationOutcome) => void) | undefined;
  function stop() {
    worker?.terminate();
    worker = undefined;
  }
  function failed() {
    stop();
    finish?.({ status: "rejected", code: "WORKER_ERROR" });
  }
  function spawn() {
    const w = createWorker();
    w.addEventListener("message", ({ data }) => {
      const result = simulationResponseSchema.safeParse(data);
      if (
        worker !== w ||
        !result.success ||
        !result.data.requestId ||
        !gate.isLatest(result.data.requestId)
      )
        return;
      const response = result.data;
      finish?.(
        response.type === "error"
          ? {
              status: "rejected",
              code:
                response.code === "INTERNAL" ? "WORKER_ERROR" : response.code,
            }
          : { status: "ok", response },
      );
    });
    w.addEventListener("error", () => {
      if (worker === w) failed();
    });
    return w;
  }
  return {
    request(input: Input<SimulationRequest>) {
      return new Promise<SimulationOutcome>((resolve) => {
        finish?.({ status: "stale" });
        const req = simulationRequestSchema.safeParse({
          ...input,
          requestId: gate.next(),
        });
        if (!req.success)
          return resolve({ status: "rejected", code: "INVALID_MESSAGE" });
        if (!checkSimulationWork(estimateWorkBytes(req.data)).ok)
          return resolve({ status: "rejected", code: "RESOURCE_LIMIT" });
        const timer = setTimeout(() => {
          stop();
          finish?.({ status: "timeout" });
        }, timeoutMs);
        finish = (o) => {
          clearTimeout(timer);
          finish = undefined;
          resolve(o);
        };
        try {
          worker ??= spawn();
          worker.postMessage(req.data);
        } catch {
          failed();
        }
      });
    },
    dispose() {
      stop();
      finish?.({ status: "stale" });
    },
  };
}
