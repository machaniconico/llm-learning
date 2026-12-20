export const resolveRunnerUrl = (base: string) =>
  base.replace(/\/?$/, "/") + "runner/index.html";
import {
  pythonResponseSchema,
  pythonRunRequestSchema,
  type PythonResponse,
  type PythonRequest,
} from "./protocol";
import { z } from "zod";
export function createPythonClient(onResponse: (r: PythonResponse) => void) {
  let frame: HTMLIFrameElement | undefined,
    port: MessagePort | undefined,
    active: PythonRequest | undefined,
    timeout: number | undefined;
  function dispose() {
    clearTimeout(timeout);
    port?.close();
    port = undefined;
    frame?.remove();
    frame = undefined;
    active = undefined;
  }
  function fail() {
    const requestId = active?.requestId ?? null;
    dispose();
    onResponse({
      type: "error",
      requestId,
      code: "LOAD_FAILED",
      message: "Python を読み込めません。再実行してください。",
    });
  }
  async function init() {
    const iframe = document.createElement("iframe");
    frame = iframe;
    iframe.title = "Python 実行環境";
    iframe.dataset.testid = "python-runner-frame";
    iframe.sandbox.add("allow-scripts");
    iframe.hidden = true;
    iframe.src = resolveRunnerUrl(import.meta.env.BASE_URL);
    const loaded = new Promise<void>((resolve) => {
      iframe.onload = () => resolve();
    });
    document.body.append(iframe);
    timeout = window.setTimeout(fail, 60000);
    async function get(file: string) {
      const response = await fetch(new URL(file, iframe.src));
      if (!response.ok) throw Error(file);
      return response;
    }
    try {
      const names = z
        .array(z.string().regex(/^[a-zA-Z0-9_.-]+$/))
        .parse(await (await get("assets.json")).json());
      const assets = Object.fromEntries(
        await Promise.all(
          names.map(
            async (name) =>
              [name, await (await get(name)).arrayBuffer()] as const,
          ),
        ),
      );
      await loaded;
      if (frame !== iframe) return;
      const channel = new MessageChannel();
      port = channel.port1;
      port.onmessage = ({ data }) => {
        const parsed = pythonResponseSchema.safeParse(data);
        if (!parsed.success || !active || frame !== iframe) return;
        const r = parsed.data;
        if (r.type === "ready") {
          clearTimeout(timeout);
          port?.postMessage(active);
          onResponse(r);
          return;
        }
        if (
          r.requestId !== active.requestId &&
          !(
            r.type === "error" &&
            r.code === "LOAD_FAILED" &&
            r.requestId === null
          )
        )
          return;
        active = undefined;
        if (r.type === "error") dispose();
        else if (r.mode === "grade") {
          // Keep the sandbox mounted for inspection, but retire the interpreter
          // that has seen the grading harness before accepting any further code.
          port?.postMessage({ type: "stop" });
          port?.close();
          port = undefined;
        }
        onResponse(r);
      };
      iframe.contentWindow!.postMessage({ type: "init", assets }, "*", [
        channel.port2,
        ...Object.values(assets),
      ]);
    } catch {
      if (frame === iframe) fail();
    }
  }
  return {
    get ready() {
      return !!port && !active;
    },
    dispose,
    stop() {
      port?.postMessage({ type: "stop" });
      dispose();
    },
    run(req: PythonRequest) {
      if (active) return;
      // Never grade inside an interpreter modified by an earlier practice run.
      if (req.type === "grade" || !port) dispose();
      active = pythonRunRequestSchema.parse(req);
      if (port) port.postMessage(active);
      else void init();
    },
  };
}
