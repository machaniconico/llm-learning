import {
  pythonResponseSchema,
  pythonRunRequestSchema,
} from "../src/runtime/protocol";
import { PYTHON_TIMEOUT_MS } from "../src/runtime/resource-budget";
import { z } from "zod";
const init = z
  .object({
    type: z.literal("init"),
    assets: z.record(z.instanceof(ArrayBuffer)),
  })
  .strict();
function connect(event: MessageEvent) {
  if (
    event.source !== parent ||
    event.origin !== location.origin ||
    event.ports.length !== 1
  )
    return;
  const data = init.safeParse(event.data);
  if (!data.success) return;
  removeEventListener("message", connect);
  const port = event.ports[0]!,
    assets = data.data.assets;
  const url = URL.createObjectURL(
    new Blob([assets["pyodide-worker.js"]!], { type: "text/javascript" }),
  );
  delete assets["pyodide-worker.js"];
  const worker = new Worker(url);
  URL.revokeObjectURL(url);
  const channel = new MessageChannel();
  let current: number | null = null,
    timer: number | undefined;
  function fail(
    code: "TIMEOUT" | "LOAD_FAILED" | "STOPPED" | "INVALID_MESSAGE",
  ) {
    worker.terminate();
    clearTimeout(timer);
    port.postMessage({
      type: "error",
      code,
      requestId: current,
      message: code,
    });
  }
  worker.onerror = () => fail("LOAD_FAILED");
  channel.port1.onmessage = ({ data }) => {
    const parsed = pythonResponseSchema.safeParse(data);
    if (!parsed.success)
      return fail(current === null ? "LOAD_FAILED" : "INVALID_MESSAGE");
    const msg = parsed.data;
    if (msg.type !== "ready" && msg.requestId !== current) return;
    clearTimeout(timer);
    current = null;
    port.postMessage(msg);
  };
  port.onmessage = ({ data }) => {
    if (
      z
        .object({ type: z.literal("stop") })
        .strict()
        .safeParse(data).success
    )
      return fail("STOPPED");
    const parsed = pythonRunRequestSchema.safeParse(data);
    if (!parsed.success || current !== null) return;
    current = parsed.data.requestId;
    timer = window.setTimeout(() => fail("TIMEOUT"), PYTHON_TIMEOUT_MS);
    channel.port1.postMessage(parsed.data);
  };
  worker.postMessage(assets, [channel.port2, ...Object.values(assets)]);
}
addEventListener("message", connect);
