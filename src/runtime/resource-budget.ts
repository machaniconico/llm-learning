export const PYTHON_CODE_MAX_BYTES = 65_536;
export const PYTHON_OUTPUT_MAX_BYTES = 32_768;
export const PYTHON_TIMEOUT_MS = 5_000;
export const SIM_TIMEOUT_MS = 3_000;
export const SIM_WORK_MAX_BYTES = 33_554_432; // 32 MiB
export type BudgetCheck = { ok: true } | { ok: false; reason: string };

import type { SimulationRequest } from "./protocol";
const size = (v: string) => new TextEncoder().encode(v).length;
const limit = (actual: number, max: number, reason: string): BudgetCheck =>
  actual >= 0 && actual <= max ? { ok: true } : { ok: false, reason };
export const checkPythonCode = (code: string) =>
  limit(size(code), PYTHON_CODE_MAX_BYTES, "CODE_TOO_LARGE");
export const checkPythonOutput = (a: string, b: string) =>
  limit(size(a) + size(b), PYTHON_OUTPUT_MAX_BYTES, "OUTPUT_TOO_LARGE");
export const checkSimulationWork = (bytes: number) =>
  limit(bytes, SIM_WORK_MAX_BYTES, "RESOURCE_LIMIT");
export const estimateWorkBytes = (r: SimulationRequest) =>
  r.type === "surface"
    ? 32768
    : r.type === "rope"
      ? 64
      : r.numHeads * r.seqLen * (r.seqLen + 3 * r.dK) * 8;
