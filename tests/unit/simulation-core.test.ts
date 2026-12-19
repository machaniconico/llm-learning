import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { matrixFromRows } from "../../src/numerics/matrix";
import { applyRope, ropeFrequency } from "../../src/numerics/rope";
import { handleSimulationRequest } from "../../src/runtime/simulation-core";

interface RopeResult {
  type: "rope-result";
  requestId: number;
  m: number;
  pairIndex: number;
  theta: number;
  rope2d: { x: number; y: number };
  helix: { x: number; y: number; z: number };
  workBytes: number;
}

interface MapResult {
  type: "attention-map-result";
  requestId: number;
  weights: number[][][];
  workBytes: number;
}

function rope(m: number, pairIndex: number, headDim = 128, requestId = 7) {
  return handleSimulationRequest({
    type: "rope",
    requestId,
    m,
    pairIndex,
    headDim,
    base: 10_000,
  }) as unknown as RopeResult;
}

function attentionMap(patch: Record<string, unknown> = {}) {
  return handleSimulationRequest({
    type: "attention-map",
    requestId: 11,
    seqLen: 6,
    dK: 4,
    numHeads: 3,
    causal: true,
    seed: 5,
    ...patch,
  }) as unknown as MapResult;
}

describe("R1 simulation core: rope requests", () => {
  it("echoes the request id and the coordinates it computed", () => {
    const out = rope(300, 5);
    expect(out.type).toBe("rope-result");
    expect(out.requestId).toBe(7);
    expect(out.m).toBe(300);
    expect(out.pairIndex).toBe(5);
    expect(out.theta).toBeCloseTo(ropeFrequency(5, 128, 10_000), 15);
  });

  it("makes the 3D point agree with the 2D rotation within 1e-10", () => {
    for (const [m, i] of [
      [0, 0],
      [1, 0],
      [300, 5],
      [512, 63],
      [137, 31],
    ] as const) {
      const out = rope(m, i);
      const unit = new Array<number>(128).fill(0);
      unit[2 * i] = 1;
      const rotated = applyRope(matrixFromRows([unit]), [m]);
      const x = rotated.data[2 * i] as number;
      const y = rotated.data[2 * i + 1] as number;
      expect(Math.abs(out.rope2d.x - x)).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(out.rope2d.y - y)).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(out.helix.x - out.rope2d.x)).toBeLessThanOrEqual(1e-10);
      expect(Math.abs(out.helix.y - out.rope2d.y)).toBeLessThanOrEqual(1e-10);
      expect(out.helix.z).toBe(m);
    }
  });

  it("matches cos and sin of m times theta", () => {
    const out = rope(200, 10);
    expect(out.rope2d.x).toBeCloseTo(Math.cos(200 * out.theta), 10);
    expect(out.rope2d.y).toBeCloseTo(Math.sin(200 * out.theta), 10);
  });
});

describe("R1 simulation core: attention-map requests", () => {
  it("returns one n x n distribution per head with rows summing to 1", () => {
    const out = attentionMap();
    expect(out.type).toBe("attention-map-result");
    expect(out.requestId).toBe(11);
    expect(out.weights).toHaveLength(3);
    for (const head of out.weights) {
      expect(head).toHaveLength(6);
      for (const row of head) {
        expect(row).toHaveLength(6);
        const total = row.reduce((a, b) => a + b, 0);
        expect(Math.abs(total - 1)).toBeLessThanOrEqual(1e-6);
      }
    }
  });

  it("zeroes the upper triangle when causal", () => {
    const out = attentionMap({ causal: true });
    for (const head of out.weights) {
      for (let i = 0; i < head.length; i += 1) {
        for (let j = i + 1; j < head.length; j += 1) {
          expect(Math.abs((head[i] as number[])[j] as number)).toBeLessThanOrEqual(
            1e-12,
          );
        }
      }
    }
  });

  it("keeps future positions visible when not causal", () => {
    const out = attentionMap({ causal: false });
    const head = out.weights[0] as number[][];
    expect((head[0] as number[])[5] as number).toBeGreaterThan(0);
  });

  it("is deterministic per seed and varies across seeds", () => {
    const a = attentionMap({ seed: 5 });
    const b = attentionMap({ seed: 5 });
    const c = attentionMap({ seed: 6 });
    expect(a.weights).toEqual(b.weights);
    expect(a.weights).not.toEqual(c.weights);
  });

  it("reports a non-negative work estimate", () => {
    expect(attentionMap().workBytes).toBeGreaterThan(0);
  });
});

describe("R1 simulation core: rejection paths never throw", () => {
  it("rejects oversized work with RESOURCE_LIMIT and keeps the request id", () => {
    const out = handleSimulationRequest({
      type: "attention-map",
      requestId: 21,
      seqLen: 2048,
      dK: 64,
      numHeads: 8,
      causal: true,
      seed: 1,
    });
    expect(out).toMatchObject({
      type: "error",
      requestId: 21,
      code: "RESOURCE_LIMIT",
    });
  });

  it("rejects malformed requests with INVALID_MESSAGE", () => {
    const outOfRange = handleSimulationRequest({
      type: "rope",
      requestId: 3,
      m: 600,
      pairIndex: 0,
      headDim: 128,
      base: 10_000,
    });
    expect(outOfRange).toMatchObject({
      type: "error",
      requestId: 3,
      code: "INVALID_MESSAGE",
    });
    for (const raw of [null, undefined, "garbage", 42, [], {}]) {
      expect(handleSimulationRequest(raw)).toMatchObject({
        type: "error",
        requestId: null,
        code: "INVALID_MESSAGE",
      });
    }
  });

  it("survives arbitrary input", () => {
    fc.assert(
      fc.property(fc.anything(), (raw) => {
        const out = handleSimulationRequest(raw);
        expect(["rope-result", "attention-map-result", "error"]).toContain(
          out.type,
        );
      }),
      { seed: 5, numRuns: 200 },
    );
  });
});
