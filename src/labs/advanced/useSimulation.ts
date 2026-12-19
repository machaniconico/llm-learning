import { useEffect, useRef, useState } from "react";
import { createLatestGate } from "../../runtime/protocol";
import { SIM_TIMEOUT_MS } from "../../runtime/resource-budget";
import {
  requestSchema,
  responseSchema,
  fitsBudget,
  type Job,
  type Result,
} from "../../runtime/lab-protocol";

type Outcome = { job: Job; result?: Result; error?: string };
export function useSimulation(job: Job | null) {
  const [outcome, set] = useState<Outcome>();
  const [attempt, retry] = useState(0);
  const gate = useRef(createLatestGate());
  useEffect(() => {
    if (!job) return;
    const requestId = gate.current.next();
    const hooks = window as Window & {
      __LLM_LEARNING_TEST__?: { simDelayMs: number };
    };
    const request = requestSchema.safeParse({
      job,
      requestId,
      delay: hooks.__LLM_LEARNING_TEST__?.simDelayMs ?? 0,
    });
    if (!request.success || !fitsBudget(job)) {
      set({ job, error: "入力値と作業領域の上限を確認してください。" });
      return;
    }
    let worker: Worker | undefined;
    let active = true;
    function stop() {
      active = false;
      clearTimeout(timer);
      worker?.terminate();
    }
    function finish(value: Outcome) {
      if (!active || !gate.current.isLatest(requestId)) return;
      stop();
      set(value);
    }
    const timer = setTimeout(
      () =>
        finish({
          job,
          error:
            "計算が3秒以内に終わりません。ほかの処理が落ち着いてから再試行してください。",
        }),
      SIM_TIMEOUT_MS,
    );
    const failed = () =>
      finish({
        job,
        error: "計算を完了できませんでした。接続と入力値を確認してください。",
      });
    try {
      worker = new Worker(
        new URL("../../runtime/lab-simulation.worker.ts", import.meta.url),
        { type: "module" },
      );
      worker.onmessage = ({ data }) => {
        const answer = responseSchema.safeParse(data);
        if (!answer.success || answer.data.type !== job.type) {
          failed();
          return;
        }
        if (gate.current.isLatest(answer.data.requestId))
          finish({ job, result: answer.data });
      };
      worker.onerror = failed;
      worker.onmessageerror = failed;
      worker.postMessage(request.data);
    } catch {
      failed();
    }
    return stop;
  }, [job, attempt]);
  return {
    outcome: outcome?.job === job ? outcome : undefined,
    retry: () => {
      set(undefined);
      retry((a) => a + 1);
    },
  };
}
