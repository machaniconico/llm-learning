import { useState } from "react";
import { z } from "zod";
import { scaleLog } from "d3-scale";
import { useMission } from "../components/CourseKit";
import { formatBytesIEC } from "../numerics/cost-models";
import { estimate, fitRuns } from "../numerics/lab-budget";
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
type Runs = z.infer<typeof schema>["scaling"]["points"];
function ScalingPlot({
  slug,
  points,
  finish,
}: {
  slug: string;
  points: Runs;
  finish: () => void;
}) {
  const [fit, set] = useState<ReturnType<typeof fitRuns>>();
  const xValues = points.map((p) => p.params),
    yValues = points.map((p) => p.heldOutLoss);
  const ys = [...yValues, ...(fit?.ends.map((d) => d.y) ?? [])];
  const x = scaleLog()
    .domain([Math.min(...xValues), Math.max(...xValues)])
    .range([64, 365]);
  const ymin = Math.min(...ys),
    ymax = Math.max(...ys);
  const y = scaleLog().domain([ymin, ymax]).range([172, 18]);
  return (
    <>
      <h3>小さなモデルでべき乗則を調べる</h3>
      <p>
        各点は幅を変えて {format(points[0]!.tokens)}{" "}
        トークンずつ訓練した実測値です。上の見積もりとは独立した実験です。
      </p>
      <figure
        className="series"
        data-testid="live-diagram"
        data-diagram-id="scaling-runs"
        data-source="fixture"
        data-fixture={slug}
        data-plotted={JSON.stringify([...xValues, ...yValues])}
        aria-label="パラメータ数と検証損失の両対数散布図"
      >
        <svg viewBox="0 0 390 218" aria-hidden="true" fontSize="14">
          <path className="axis" d="M55 10V182H376" />
          <text x={50} y={22} textAnchor="end">
            {brief(ymax)}
          </text>
          <text x={50} y={175} textAnchor="end">
            {brief(ymin)}
          </text>
          {fit && (
            <polyline
              points={fit.ends.map((d) => x(d.x) + "," + y(d.y)).join(" ")}
              className="reference-line"
            />
          )}
          {points.map((p) => (
            <g key={p.params}>
              <circle
                cx={x(p.params)}
                cy={y(p.heldOutLoss)}
                r={5}
                fill="var(--color-accent)"
                data-testid="scaling-point"
                data-x={p.params}
                data-y={p.heldOutLoss}
              />
              <text x={x(p.params)} y="203" textAnchor="middle">
                {p.params}
              </text>
            </g>
          ))}
        </svg>
        <figcaption>
          横軸はパラメータ数、縦軸は検証損失。どちらも対数目盛りです。
          {fit && "破線は最小二乗法で求めた直線です。"}
        </figcaption>
      </figure>
      <details>
        <summary>各点の数値を読む</summary>
        <table>
          <thead>
            <tr>
              <th>パラメータ数</th>
              <th>検証損失</th>
            </tr>
          </thead>
          <tbody>
            {points.map((p) => (
              <tr key={p.params}>
                <td>{format(p.params)}</td>
                <td>{p.heldOutLoss.toFixed(6)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
      <button
        className="primary"
        data-testid="scaling-fit-run"
        onClick={() => {
          set(fitRuns(points));
          finish();
        }}
      >
        両対数の直線を当てはめる
      </button>
      {fit && (
        <div className="reading" role="status">
          傾き（指数）{" "}
          <strong data-testid="scaling-exponent" data-value={fit.exponent}>
            {fit.exponent.toFixed(5)}
          </strong>
          　切片 {fit.intercept.toFixed(5)}
          <p>
            同じトークン数で規模を増やしたときの傾向です。この少数の点から、大規模モデルの性能までは決められません。
          </p>
        </div>
      )}
    </>
  );
}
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
            slug={slug}
            finish={() => complete(2)}
          />
        )}
      </Fixture>
    </div>
  );
}
