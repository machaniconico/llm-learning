import { describe, expect, it } from "vitest";
import {
  createLatestGate,
  pythonResponseSchema,
  pythonRunRequestSchema,
  simulationRequestSchema,
  simulationResponseSchema,
} from "../../src/runtime/protocol";

describe("R1 protocol: python run requests", () => {
  const ok = { type: "run", requestId: 1, code: "print(1)" };

  it("accepts run and grade requests", () => {
    expect(pythonRunRequestSchema.safeParse(ok).success).toBe(true);
    expect(
      pythonRunRequestSchema.safeParse({
        type: "grade",
        requestId: 2,
        code: "x = 1",
        hiddenTests: "def test_a():\n    assert True\n",
      }).success,
    ).toBe(true);
  });

  it("requires non-empty hidden tests for grading", () => {
    const grade = { type: "grade", requestId: 2, code: "x = 1" };
    expect(pythonRunRequestSchema.safeParse(grade).success).toBe(false);
    expect(
      pythonRunRequestSchema.safeParse({ ...grade, hiddenTests: "" }).success,
    ).toBe(false);
  });

  it.each([0, -1, 1.5, Number.NaN, "1", null])(
    "rejects requestId %j",
    (requestId) => {
      expect(
        pythonRunRequestSchema.safeParse({ ...ok, requestId }).success,
      ).toBe(false);
    },
  );

  it("rejects unknown types, missing fields and extra keys", () => {
    expect(
      pythonRunRequestSchema.safeParse({ ...ok, type: "eval" }).success,
    ).toBe(false);
    expect(
      pythonRunRequestSchema.safeParse({ type: "run", requestId: 1 }).success,
    ).toBe(false);
    expect(
      pythonRunRequestSchema.safeParse({ ...ok, extra: true }).success,
    ).toBe(false);
    expect(pythonRunRequestSchema.safeParse("garbage").success).toBe(false);
    expect(pythonRunRequestSchema.safeParse(null).success).toBe(false);
  });

  it("enforces the 64 KiB code limit in UTF-8 bytes", () => {
    const sized = (code: string) =>
      pythonRunRequestSchema.safeParse({ ...ok, code }).success;
    expect(sized("a".repeat(65_536))).toBe(true);
    expect(sized("a".repeat(65_537))).toBe(false);
    expect(sized("あ".repeat(21_845))).toBe(true);
    expect(sized("あ".repeat(21_846))).toBe(false);
  });
});

describe("R1 protocol: python responses", () => {
  const result = {
    type: "result",
    requestId: 3,
    mode: "run",
    ok: true,
    stdout: "hello\n",
    stderr: "",
    durationMs: 12.5,
  };

  it("accepts ready, result and error messages", () => {
    expect(pythonResponseSchema.safeParse({ type: "ready" }).success).toBe(true);
    expect(pythonResponseSchema.safeParse(result).success).toBe(true);
    expect(
      pythonResponseSchema.safeParse({
        type: "error",
        requestId: null,
        code: "LOAD_FAILED",
        message: "pyodide failed to load",
      }).success,
    ).toBe(true);
  });

  it("accepts a graded result", () => {
    expect(
      pythonResponseSchema.safeParse({
        ...result,
        mode: "grade",
        grade: {
          passed: 1,
          total: 2,
          results: [
            { name: "test_a", passed: true, message: "" },
            { name: "test_b", passed: false, message: "AssertionError" },
          ],
        },
      }).success,
    ).toBe(true);
  });

  it.each([
    "CODE_TOO_LARGE",
    "OUTPUT_TOO_LARGE",
    "TIMEOUT",
    "LOAD_FAILED",
    "INVALID_MESSAGE",
    "RUNTIME_ERROR",
    "STOPPED",
  ])("accepts error code %s", (code) => {
    expect(
      pythonResponseSchema.safeParse({
        type: "error",
        requestId: 4,
        code,
        message: "m",
      }).success,
    ).toBe(true);
  });

  it("rejects unknown codes and forged shapes", () => {
    const base = { type: "error", requestId: 4, message: "m" };
    expect(
      pythonResponseSchema.safeParse({ ...base, code: "WHATEVER" }).success,
    ).toBe(false);
    expect(
      pythonResponseSchema.safeParse({ ...result, requestId: null }).success,
    ).toBe(false);
    expect(
      pythonResponseSchema.safeParse({ ...result, durationMs: -1 }).success,
    ).toBe(false);
    expect(
      pythonResponseSchema.safeParse({ ...result, extra: 1 }).success,
    ).toBe(false);
    expect(pythonResponseSchema.safeParse({ type: "ready", x: 1 }).success).toBe(
      false,
    );
    expect(pythonResponseSchema.safeParse(undefined).success).toBe(false);
  });

  it("enforces the combined 32 KiB output limit", () => {
    const sized = (stdout: string, stderr: string) =>
      pythonResponseSchema.safeParse({ ...result, stdout, stderr }).success;
    expect(sized("a".repeat(32_768), "")).toBe(true);
    expect(sized("a".repeat(32_768), "b")).toBe(false);
    expect(sized("a".repeat(20_000), "b".repeat(12_768))).toBe(true);
    expect(sized("a".repeat(20_000), "b".repeat(12_769))).toBe(false);
  });
});

describe("R1 protocol: simulation requests", () => {
  const rope = {
    type: "rope",
    requestId: 1,
    m: 100,
    pairIndex: 3,
    headDim: 128,
    base: 10_000,
  };
  const map = {
    type: "attention-map",
    requestId: 2,
    seqLen: 8,
    dK: 16,
    numHeads: 2,
    causal: true,
    seed: 42,
  };

  it("accepts valid requests including the m range edges", () => {
    expect(simulationRequestSchema.safeParse(rope).success).toBe(true);
    expect(simulationRequestSchema.safeParse({ ...rope, m: 0 }).success).toBe(
      true,
    );
    expect(simulationRequestSchema.safeParse({ ...rope, m: 512 }).success).toBe(
      true,
    );
    expect(simulationRequestSchema.safeParse(map).success).toBe(true);
  });

  it.each([
    { m: -1 },
    { m: 513 },
    { m: Number.NaN },
    { pairIndex: -1 },
    { pairIndex: 64 },
    { pairIndex: 1.5 },
    { headDim: 7 },
    { headDim: 0 },
    { headDim: 258 },
    { base: 0 },
    { base: -10 },
    { requestId: 0 },
    { unexpected: 1 },
  ])("rejects rope variation %j", (patch) => {
    expect(
      simulationRequestSchema.safeParse({ ...rope, ...patch }).success,
    ).toBe(false);
  });

  it.each([
    { seqLen: 0 },
    { seqLen: 4097 },
    { dK: 0 },
    { dK: 257 },
    { numHeads: 0 },
    { numHeads: 65 },
    { causal: "yes" },
    { seed: 1.5 },
  ])("rejects attention-map variation %j", (patch) => {
    expect(
      simulationRequestSchema.safeParse({ ...map, ...patch }).success,
    ).toBe(false);
  });

  it("rejects unknown request types", () => {
    expect(
      simulationRequestSchema.safeParse({ type: "eval", requestId: 1 }).success,
    ).toBe(false);
  });
});

describe("R1 protocol: simulation responses", () => {
  it("accepts rope-result, attention-map-result and error", () => {
    expect(
      simulationResponseSchema.safeParse({
        type: "rope-result",
        requestId: 1,
        m: 3,
        pairIndex: 0,
        theta: 1,
        rope2d: { x: 0.1, y: 0.2 },
        helix: { x: 0.1, y: 0.2, z: 3 },
        workBytes: 64,
      }).success,
    ).toBe(true);
    expect(
      simulationResponseSchema.safeParse({
        type: "attention-map-result",
        requestId: 2,
        weights: [[[1]]],
        workBytes: 8,
      }).success,
    ).toBe(true);
    expect(
      simulationResponseSchema.safeParse({
        type: "error",
        requestId: null,
        code: "RESOURCE_LIMIT",
        message: "too big",
      }).success,
    ).toBe(true);
  });

  it("rejects unknown error codes and extra keys", () => {
    expect(
      simulationResponseSchema.safeParse({
        type: "error",
        requestId: 1,
        code: "BOOM",
        message: "x",
      }).success,
    ).toBe(false);
    expect(
      simulationResponseSchema.safeParse({
        type: "error",
        requestId: 1,
        code: "INTERNAL",
        message: "x",
        extra: true,
      }).success,
    ).toBe(false);
  });
});

describe("R1 protocol: latest request gate", () => {
  it("issues increasing ids starting at 1 and only the latest is current", () => {
    const gate = createLatestGate();
    const first = gate.next();
    expect(first).toBe(1);
    expect(gate.isLatest(first)).toBe(true);
    const second = gate.next();
    expect(second).toBe(2);
    expect(gate.isLatest(first)).toBe(false);
    expect(gate.isLatest(second)).toBe(true);
    expect(gate.isLatest(99)).toBe(false);
  });

  it("starts with nothing latest", () => {
    const gate = createLatestGate();
    expect(gate.isLatest(0)).toBe(false);
    expect(gate.isLatest(1)).toBe(false);
  });
});
