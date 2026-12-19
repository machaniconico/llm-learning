import { describe, expect, it } from "vitest";
import {
  PYTHON_CODE_MAX_BYTES,
  PYTHON_OUTPUT_MAX_BYTES,
  PYTHON_TIMEOUT_MS,
  SIM_TIMEOUT_MS,
  SIM_WORK_MAX_BYTES,
  checkPythonCode,
  checkPythonOutput,
  checkSimulationWork,
  estimateWorkBytes,
} from "../../src/runtime/resource-budget";

describe("R1 resource budgets: constants", () => {
  it("pins the documented limits", () => {
    expect(PYTHON_CODE_MAX_BYTES).toBe(64 * 1024);
    expect(PYTHON_OUTPUT_MAX_BYTES).toBe(32 * 1024);
    expect(PYTHON_TIMEOUT_MS).toBe(5000);
    expect(SIM_TIMEOUT_MS).toBe(3000);
    expect(SIM_WORK_MAX_BYTES).toBe(32 * 1024 * 1024);
  });
});

describe("R1 resource budgets: Python code size (UTF-8 bytes)", () => {
  it("accepts exactly 64 KiB and rejects one byte more", () => {
    expect(checkPythonCode("a".repeat(65_536)).ok).toBe(true);
    expect(checkPythonCode("a".repeat(65_537)).ok).toBe(false);
  });

  it("counts bytes, not characters", () => {
    // Each character is 3 bytes in UTF-8.
    expect(checkPythonCode("あ".repeat(21_845)).ok).toBe(true);
    expect(checkPythonCode("あ".repeat(21_846)).ok).toBe(false);
  });

  it("accepts empty code", () => {
    expect(checkPythonCode("").ok).toBe(true);
  });

  it("explains the rejection", () => {
    const out = checkPythonCode("a".repeat(70_000));
    expect(out.ok).toBe(false);
    if (!out.ok) {
      expect(out.reason.length).toBeGreaterThan(0);
    }
  });
});

describe("R1 resource budgets: stdout and stderr share 32 KiB", () => {
  it("accepts the exact total", () => {
    expect(checkPythonOutput("a".repeat(32_768), "").ok).toBe(true);
    expect(checkPythonOutput("a".repeat(16_384), "b".repeat(16_384)).ok).toBe(
      true,
    );
  });

  it("rejects one byte more, split across streams or not", () => {
    expect(checkPythonOutput("a".repeat(32_769), "").ok).toBe(false);
    expect(checkPythonOutput("a".repeat(32_768), "b").ok).toBe(false);
    expect(checkPythonOutput("", "b".repeat(32_769)).ok).toBe(false);
  });

  it("counts UTF-8 bytes", () => {
    expect(checkPythonOutput("あ".repeat(10_922), "").ok).toBe(true);
    expect(checkPythonOutput("あ".repeat(10_923), "").ok).toBe(false);
  });
});

describe("R1 resource budgets: simulation working set (32 MiB)", () => {
  it("accepts up to the limit and rejects beyond it", () => {
    expect(checkSimulationWork(0).ok).toBe(true);
    expect(checkSimulationWork(33_554_432).ok).toBe(true);
    expect(checkSimulationWork(33_554_433).ok).toBe(false);
  });

  it.each([Number.NaN, Number.POSITIVE_INFINITY, -1])(
    "rejects %s",
    (bytes) => {
      expect(checkSimulationWork(bytes).ok).toBe(false);
    },
  );

  it("estimates attention-map work as weights plus Q/K/V", () => {
    const bytes = estimateWorkBytes({
      type: "attention-map",
      requestId: 1,
      seqLen: 100,
      dK: 16,
      numHeads: 2,
      causal: true,
      seed: 1,
    });
    expect(bytes).toBe(2 * 100 * 100 * 8 + 3 * 2 * 100 * 16 * 8);
  });

  it("flags oversized attention maps and passes small ones", () => {
    const big = estimateWorkBytes({
      type: "attention-map",
      requestId: 1,
      seqLen: 2048,
      dK: 64,
      numHeads: 8,
      causal: true,
      seed: 1,
    });
    expect(checkSimulationWork(big).ok).toBe(false);
    const small = estimateWorkBytes({
      type: "attention-map",
      requestId: 1,
      seqLen: 64,
      dK: 64,
      numHeads: 8,
      causal: false,
      seed: 1,
    });
    expect(checkSimulationWork(small).ok).toBe(true);
  });

  it("keeps rope requests tiny", () => {
    const bytes = estimateWorkBytes({
      type: "rope",
      requestId: 1,
      m: 512,
      pairIndex: 63,
      headDim: 128,
      base: 10_000,
    });
    expect(bytes).toBeGreaterThanOrEqual(0);
    expect(checkSimulationWork(bytes).ok).toBe(true);
  });
});
