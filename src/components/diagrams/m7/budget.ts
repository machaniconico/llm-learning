import { estimate } from "../../../numerics/lab-budget";

export const example = {
  params: 120_000_000,
  tokens: 3_000_000_000,
  "peak-tflops": 100,
  utilization: 50,
  gpus: 3,
  price: 2,
  bytes: 2,
};
export const baseline = estimate(example);
