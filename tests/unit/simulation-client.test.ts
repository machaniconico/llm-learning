import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  createSimulationClient,
  type SimulationOutcome,
  type WorkerLike,
} from "../../src/runtime/simulation-client";
import { handleSimulationRequest } from "../../src/runtime/simulation-core";

type Listener = (event: unknown) => void;

class FakeWorker implements WorkerLike {
  messages: Record<string, unknown>[] = [];
  terminated = false;
  private listeners: Record<"message" | "error", Listener[]> = {
    message: [],
    error: [],
  };

  postMessage(message: unknown): void {
    this.messages.push(message as Record<string, unknown>);
  }

  terminate(): void {
    this.terminated = true;
  }

  addEventListener(type: "message" | "error", listener: Listener): void {
    this.listeners[type].push(listener);
  }

  emit(data: unknown): void {
    for (const listener of this.listeners.message) {
      listener({ data });
    }
  }

  fail(): void {
    for (const listener of this.listeners.error) {
      listener({ message: "worker crashed" });
    }
  }

  respondTo(index: number): void {
    this.emit(handleSimulationRequest(this.messages[index]));
  }
}

const ROPE = { type: "rope", m: 10, pairIndex: 1, headDim: 8, base: 10_000 } as const;

function setup(timeoutMs?: number) {
  const workers: FakeWorker[] = [];
  const client = createSimulationClient({
    createWorker: () => {
      const worker = new FakeWorker();
      workers.push(worker);
      return worker;
    },
    ...(timeoutMs === undefined ? {} : { timeoutMs }),
  });
  return { client, workers };
}

function track(promise: Promise<SimulationOutcome>) {
  const state: { outcome: SimulationOutcome | null } = { outcome: null };
  void promise.then((outcome) => {
    state.outcome = outcome;
  });
  return state;
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("R1 simulation client: request ids and latest-only rendering", () => {
  it("posts a numbered request and resolves ok with the matching response", async () => {
    const { client, workers } = setup();
    const pending = client.request(ROPE);
    const worker = workers[0] as FakeWorker;
    expect(workers).toHaveLength(1);
    expect(worker.messages).toHaveLength(1);
    expect(typeof worker.messages[0]?.requestId).toBe("number");
    expect(worker.messages[0]).toMatchObject(ROPE);
    worker.respondTo(0);
    const outcome = await pending;
    expect(outcome.status).toBe("ok");
    if (outcome.status === "ok") {
      expect(outcome.response.requestId).toBe(worker.messages[0]?.requestId);
    }
  });

  it("marks older requests stale and drops their late responses", async () => {
    const { client, workers } = setup();
    const first = client.request({ ...ROPE, m: 1 });
    const second = client.request({ ...ROPE, m: 2 });
    const worker = workers[0] as FakeWorker;
    expect(await first).toEqual({ status: "stale" });
    const [a, b] = worker.messages;
    expect((b?.requestId as number) > (a?.requestId as number)).toBe(true);

    const state = track(second);
    worker.respondTo(0);
    await vi.advanceTimersByTimeAsync(0);
    expect(state.outcome).toBeNull();

    worker.respondTo(1);
    const outcome = await second;
    expect(outcome.status).toBe("ok");
    if (outcome.status === "ok") {
      expect(outcome.response.requestId).toBe(b?.requestId);
    }
  });

  it("reuses one worker for consecutive requests", async () => {
    const { client, workers } = setup();
    const first = client.request(ROPE);
    (workers[0] as FakeWorker).respondTo(0);
    await first;
    const second = client.request({ ...ROPE, m: 11 });
    (workers[0] as FakeWorker).respondTo(1);
    await second;
    expect(workers).toHaveLength(1);
  });
});

describe("R1 simulation client: 3000 ms timeout", () => {
  it("stays pending at 2999 ms and times out at 3000 ms", async () => {
    const { client, workers } = setup();
    const state = track(client.request(ROPE));
    await vi.advanceTimersByTimeAsync(2999);
    expect(state.outcome).toBeNull();
    expect((workers[0] as FakeWorker).terminated).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    expect(state.outcome).toEqual({ status: "timeout" });
    expect((workers[0] as FakeWorker).terminated).toBe(true);
  });

  it("recovers with a fresh worker for the next request", async () => {
    const { client, workers } = setup();
    const timedOut = track(client.request(ROPE));
    await vi.advanceTimersByTimeAsync(3000);
    expect(timedOut.outcome).toEqual({ status: "timeout" });

    const next = client.request({ ...ROPE, m: 20 });
    expect(workers).toHaveLength(2);
    (workers[1] as FakeWorker).respondTo(0);
    const outcome = await next;
    expect(outcome.status).toBe("ok");
  });

  it("honours a custom timeout", async () => {
    const { client } = setup(500);
    const state = track(client.request(ROPE));
    await vi.advanceTimersByTimeAsync(499);
    expect(state.outcome).toBeNull();
    await vi.advanceTimersByTimeAsync(1);
    expect(state.outcome).toEqual({ status: "timeout" });
  });

  it("restarts the clock for a newer request", async () => {
    const { client, workers } = setup();
    void client.request({ ...ROPE, m: 1 });
    await vi.advanceTimersByTimeAsync(2000);
    const second = track(client.request({ ...ROPE, m: 2 }));
    await vi.advanceTimersByTimeAsync(2000);
    expect(second.outcome).toBeNull();
    (workers[0] as FakeWorker).respondTo(1);
    await vi.advanceTimersByTimeAsync(0);
    expect(second.outcome?.status).toBe("ok");
  });
});

describe("R1 simulation client: 32 MiB pre-rejection and bad responses", () => {
  it("rejects oversized work without posting to the worker", async () => {
    const { client, workers } = setup();
    const outcome = await client.request({
      type: "attention-map",
      seqLen: 4096,
      dK: 64,
      numHeads: 64,
      causal: true,
      seed: 1,
    });
    expect(outcome).toEqual({ status: "rejected", code: "RESOURCE_LIMIT" });
    expect(workers.every((w) => w.messages.length === 0)).toBe(true);
  });

  it("ignores responses that fail schema validation", async () => {
    const { client, workers } = setup();
    const worker = () => workers[0] as FakeWorker;
    const state = track(client.request(ROPE));
    const requestId = worker().messages[0]?.requestId;
    worker().emit({ type: "rope-result", requestId, bogus: true });
    worker().emit("not an object");
    worker().emit(null);
    await vi.advanceTimersByTimeAsync(0);
    expect(state.outcome).toBeNull();
    worker().respondTo(0);
    await vi.advanceTimersByTimeAsync(0);
    expect(state.outcome?.status).toBe("ok");
  });

  it("maps error responses and worker crashes to rejections", async () => {
    const first = setup();
    const a = first.client.request(ROPE);
    const idA = (first.workers[0] as FakeWorker).messages[0]?.requestId;
    (first.workers[0] as FakeWorker).emit({
      type: "error",
      requestId: idA,
      code: "RESOURCE_LIMIT",
      message: "too big",
    });
    expect(await a).toEqual({ status: "rejected", code: "RESOURCE_LIMIT" });

    const second = setup();
    const b = second.client.request(ROPE);
    const idB = (second.workers[0] as FakeWorker).messages[0]?.requestId;
    (second.workers[0] as FakeWorker).emit({
      type: "error",
      requestId: idB,
      code: "INTERNAL",
      message: "oops",
    });
    expect(await b).toEqual({ status: "rejected", code: "WORKER_ERROR" });

    const third = setup();
    const c = third.client.request(ROPE);
    (third.workers[0] as FakeWorker).fail();
    expect(await c).toEqual({ status: "rejected", code: "WORKER_ERROR" });
  });

  it("terminates the worker on dispose", async () => {
    const { client, workers } = setup();
    void client.request(ROPE);
    client.dispose();
    expect((workers[0] as FakeWorker).terminated).toBe(true);
  });
});
