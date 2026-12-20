import { z } from "zod";
import ScalingPlot from "../components/diagrams/m7/ScalingPlot";
import { useMission } from "../components/CourseKit";
import { formatBytesIEC } from "../numerics/cost-models";
import { estimate } from "../numerics/lab-budget";
import { Fixture } from "./advanced/Fixture";
import { useFields, format, brief } from "./advanced/Fields";
const schema = z.object({
  scaling: z.object({
    fit: z.object({
      xColumn: z.literal("params"),
      yColumn: z.literal("heldOutLoss"),
    }),
    points: z
      .array(
        z.object({
          params: z.number().int().positive(),
          tokens: z.number().int().positive(),
          heldOutLoss: z.number().finite().positive(),
        }),
      )
      .min(3)
      .max(1000)
      .refine(
        (points) => new Set(points.map((p) => p.params)).size === points.length,
      ),
  }),
});
const fields = {
  params: { label: "パラメータ数 N", initial: 7_000_000_000 },
  tokens: { label: "訓練トークン数 D", initial: 140_000_000_000 },
  "peak-tflops": {
    label: "1台の性能（TFLOPS）",
    initial: 312,
    min: 0.000001,
    integer: false,
  },
  utilization: {
    label: "利用率（%）",
    initial: 40,
    min: 0.000001,
    max: 100,
    integer: false,
  },
  gpus: { label: "GPU 台数", initial: 1024 },
  price: {
    label: "1台1時間（米ドル）",
    initial: 2.5,
    min: 0.000001,
    integer: false,
  },
  bytes: { label: "重み1個のバイト数", initial: 2 },
};
export default function ScalingBudgetLab({ slug }: { slug: string }) {
  const { mission, complete } = useMission(slug, [
    "パラメータ数を70億から変える",
    "利用率を40%から変える",
    "実測点からべき乗則の指数を求める",
  ]);
  const budget = useFields("scaling", fields, (k, v) => {
    if (k === "params" && v !== fields.params.initial) complete(0);
    if (k === "utilization" && v !== 40) complete(1);
  });
  const estimateResult = budget.valid ? estimate(budget.values) : null;
  return (
    <div className="lab workbook" data-testid="scaling-lab">
      {mission}
      <h3>訓練の費用と時間</h3>
      <p>
        密なモデルの訓練量を 6ND で近似します。GPU
        を増やしても利用率は変わらないと仮定します。
      </p>
      {budget.fields}
      {estimateResult && (
        <div className="reading" aria-live="polite">
          計算量{" "}
          <strong data-testid="scaling-flops" data-value={estimateResult.flops}>
            {estimateResult.flops.toExponential(3)}
          </strong>{" "}
          FLOPs
          <br />
          延べ{" "}
          <strong
            data-testid="scaling-gpu-hours"
            data-value={estimateResult.gpuHours}
          >
            {format(estimateResult.gpuHours)}
          </strong>{" "}
          GPU 時間
          <p>
            所要時間 {brief(estimateResult.wallClockHours)} 時間　費用{" "}
            {format(estimateResult.costUsd)} 米ドル
          </p>
          重みだけの容量 {formatBytesIEC(estimateResult.weightBytes)}
        </div>
      )}
      <Fixture slug={slug} schema={schema}>
        {(data) => (
          <ScalingPlot
            points={data.scaling.points}
            finish={() => complete(2)}
          />
        )}
      </Fixture>
    </div>
  );
}
