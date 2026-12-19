import { pythonRunRequestSchema } from "../src/runtime/protocol";
import { PYTHON_OUTPUT_MAX_BYTES } from "../src/runtime/resource-budget";
declare const loadPyodide: typeof import("pyodide").loadPyodide;
const harness = `import json, traceback
def _grade(source, tests):
    from types import SimpleNamespace
    encode = json.dumps
    scope, checks, results = {}, {}, []
    try:
        if tests:
            exec(tests, checks)
            # Bind test functions and their NumPy operations before running the
            # submission. Its own globals remain separate from the test module.
            if "np" in checks:
                numpy = checks["np"]
                rng = SimpleNamespace(**vars(numpy.random))
                checks["np"] = SimpleNamespace(**{**vars(numpy), "random": rng})
            cases = [(name, fn) for name, fn in checks.items()
                     if name.startswith("test_") and callable(fn)]
        exec(source, scope)
        if tests:
            for name, obj in scope.items():
                checks.setdefault(name, obj)
            for name, fn in cases:
                try:
                    fn()
                    results.append(dict(name=name,passed=True,message=""))
                except BaseException as e:
                    results.append(dict(name=name,passed=False,message=str(e)[:256] or type(e).__name__))
        return encode(results)
    except BaseException:
        traceback.print_exc()
        return "null"
_grade(_source, _tests)`;
self.onmessage = async ({ data, ports }) => {
  const port = ports[0]!;
  self.onmessage = null;
  try {
    // The sandbox never fetches over the network. Pyodide reads this immutable asset set.
    self.fetch = async (input) => {
      const url = new URL(input instanceof Request ? input.url : String(input));
      const file = url.pathname.split("/").pop()!;
      if (!Object.hasOwn(data, file)) throw Error("No local asset: " + file);
      return new Response(data[file], {
        headers: {
          "Content-Type": file.endsWith(".wasm")
            ? "application/wasm"
            : "application/octet-stream",
        },
      });
    };
    const py = await loadPyodide({
      indexURL: "https://offline.invalid/",
      jsglobals: Object.create(null),
    });
    await py.loadPackage("numpy");
    port.onmessage = ({ data }) => {
      const req = pythonRunRequestSchema.parse(data);
      const { requestId, type: mode } = req;
      let bytes = 0;
      const stdout = new Uint8Array(PYTHON_OUTPUT_MAX_BYTES);
      const stderr = new Uint8Array(PYTHON_OUTPUT_MAX_BYTES);
      // Decode each complete stream once. A malformed byte must not expand into
      // three bytes in transit and push a valid raw output over the wire limit.
      function decode(stream: Uint8Array, size: number) {
        const raw = stream.subarray(0, size);
        try {
          return new TextDecoder("utf-8", { fatal: true }).decode(raw);
        } catch {
          return new TextDecoder().decode(raw).replaceAll("\uFFFD", "?");
        }
      }
      const start = performance.now();
      function capture(target: Uint8Array) {
        let size = 0;
        function write(buf: Uint8Array) {
          bytes += buf.length;
          if (bytes <= PYTHON_OUTPUT_MAX_BYTES) {
            target.set(buf, size);
            size += buf.length;
          } else if (bytes - buf.length <= PYTHON_OUTPUT_MAX_BYTES)
            port.postMessage({
              type: "error",
              requestId,
              code: "OUTPUT_TOO_LARGE",
              message: "出力上限は 32 KiB です",
            });
          return buf.length;
        }
        return { write, text: () => decode(target, size) };
      }
      const out = capture(stdout),
        err = capture(stderr);
      py.setStdout({ write: out.write });
      py.setStderr({ write: err.write });
      try {
        py.globals.set("_source", req.code);
        py.globals.set("_tests", mode === "grade" ? req.hiddenTests : "");
        const results = JSON.parse(py.runPython(harness)) as
          { name: string; passed: boolean; message: string }[] | null;
        if (bytes > PYTHON_OUTPUT_MAX_BYTES) return;
        const passed = results?.filter((r) => r.passed).length ?? 0,
          total = results?.length ?? 0;
        port.postMessage({
          type: "result",
          requestId,
          mode,
          ok: !!results && (mode === "run" || (passed === total && total > 0)),
          stdout: out.text(),
          stderr: err.text(),
          durationMs: performance.now() - start,
          ...(mode === "grade"
            ? { grade: { passed, total, results: results ?? [] } }
            : {}),
        });
      } catch (e) {
        port.postMessage({
          type: "error",
          requestId,
          code: "RUNTIME_ERROR",
          message: String(e).slice(0, 500),
        });
      }
    };
    port.postMessage({ type: "ready" });
  } catch (e) {
    port.postMessage({
      type: "error",
      requestId: null,
      code: "LOAD_FAILED",
      message: String(e).slice(0, 500),
    });
  }
};
