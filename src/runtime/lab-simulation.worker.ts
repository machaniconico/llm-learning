import { probabilities } from "../numerics/sampling";
import { bootstrapCoverage } from "../numerics/stats";
import { fitsBudget, requestSchema, type Result } from "./lab-protocol";
self.onmessage = ({ data }) => {
  const { requestId, delay, job } = requestSchema.parse(data);
  if (!fitsBudget(job)) throw new RangeError("作業領域の上限を超えました。");
  const result: Result =
    job.type === "sample"
      ? {
          type: job.type,
          requestId,
          values: probabilities(
            job.input.logits,
            job.input.temperature,
            job.input.k,
            job.input.p,
          ),
        }
      : { type: job.type, requestId, coverage: bootstrapCoverage(job.input) };
  setTimeout(() => self.postMessage(result), delay);
};
