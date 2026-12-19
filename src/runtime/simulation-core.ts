import { surface } from "../numerics/autograd";
import { ropeFrequency, ropeHelixPoint } from "../numerics/rope";
import { softmax } from "../numerics/softmax";
import { simulationRequestSchema, type SimulationResponse } from "./protocol";
import { checkSimulationWork, estimateWorkBytes } from "./resource-budget";
export function handleSimulationRequest(raw: unknown): SimulationResponse {
  let requestId: number | null = null;
  try {
    const id = (raw as { requestId?: number })?.requestId;
    if (id && Number.isInteger(id) && id > 0) requestId = id;
    const parsed = simulationRequestSchema.safeParse(raw);
    if (!parsed.success)
      return {
        type: "error",
        requestId,
        code: "INVALID_MESSAGE",
        message: "入力値を確認してください",
      };
    const r = parsed.data,
      workBytes = estimateWorkBytes(r);
    requestId = r.requestId;
    if (!checkSimulationWork(workBytes).ok)
      return {
        type: "error",
        requestId,
        code: "RESOURCE_LIMIT",
        message: "作業領域が上限を超えます",
      };
    if (r.type === "surface") {
      return {
        type: "surface-result",
        requestId,
        workBytes,
        x: r.x,
        y: r.y,
        ...surface(r.x, r.y),
      };
    }
    if (r.type === "rope") {
      const { m, pairIndex, headDim, base } = r,
        helix = ropeHelixPoint(m, pairIndex, headDim, base);
      return {
        type: "rope-result",
        m,
        pairIndex,
        theta: ropeFrequency(pairIndex, headDim, base),
        rope2d: { x: helix.x, y: helix.y },
        helix,
        workBytes,
        requestId,
      };
    }
    let state = r.seed;
    const random = () =>
      (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2147483648 - 1;
    const { seqLen: length, dK: d } = r;
    const weights = Array.from({ length: r.numHeads }, () => {
      const q = Float64Array.from({ length: length * d }, random),
        k = Float64Array.from({ length: length * d }, random);
      return Array.from({ length }, (_, i) => {
        const scores = Float64Array.from({ length }, (_, j) => {
          if (r.causal && j > i) return -Infinity;
          let score = 0;
          for (let a = 0; a < d; a++) score += q[i * d + a]! * k[j * d + a]!;
          return score / Math.sqrt(d);
        });
        return Array.from(softmax(scores));
      });
    });
    return { type: "attention-map-result", weights, requestId, workBytes };
  } catch {
    return {
      type: "error",
      requestId,
      code: "INTERNAL",
      message: "計算できませんでした",
    };
  }
}
