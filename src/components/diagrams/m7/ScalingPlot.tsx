import { useState } from "react";
import { scaleLog, scaleLinear } from "d3-scale";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { fitRuns, fittedLoss } from "../../../numerics/lab-budget";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { ChartAxis } from "../primitives/ChartAxis";
import { strokes } from "../types";

const meta = diagramMeta("M7-03");
export default function ScalingPlot({
  points,
  finish,
}: {
  points: { params: number; heldOutLoss: number; tokens: number }[];
  finish: () => void;
}) {
  const [log, setLog] = useState(true);
  const [fit, setFit] = useState<ReturnType<typeof fitRuns>>();
  const xs = points.map((p) => p.params),
    ys = points.map((p) => p.heldOutLoss);
  const bounds = [...ys, ...(fit?.ends.map((p) => p.y) ?? [])];
  const scale = log ? scaleLog : scaleLinear;
  const x = scale()
    .domain([Math.min(...xs), Math.max(...xs)])
    .range([52, 310]);
  const y = scale()
    .domain([Math.min(...bounds), Math.max(...bounds)])
    .range([155, 18]);
  const curve =
    fit &&
    Array.from({ length: 81 }, (_, i) => {
      const px = 52 + (258 * i) / 80;
      return px + "," + y(fittedLoss(fit, x.invert(px)));
    }).join(" ");
  return (
    <DiagramFrame
      meta={meta}
      fixture={meta.slug}
      plotted={[...xs, ...ys]}
      legend={[
        { style: "solid", label: "実測点" },
        ...(fit ? [{ style: "dashed" as const, label: "べき乗近似" }] : []),
      ]}
      controls={
        <div className="diagram-inputs">
          <label>
            両軸の目盛り
            <select
              value={log ? "log" : "linear"}
              onChange={(e) => setLog(e.target.value === "log")}
            >
              <option value="linear">線形軸</option>
              <option value="log">対数軸</option>
            </select>
          </label>
          <button
            type="button"
            className="primary"
            data-testid="scaling-fit-run"
            onClick={() => {
              setFit(fitRuns(points));
              finish();
            }}
          >
            両対数の直線を当てはめる
          </button>
        </div>
      }
      caption={
        <>
          横軸はパラメータ数 N、縦軸は検証損失。各モデルを {points[0]!.tokens}{" "}
          トークンずつ訓練しました。
          {log
            ? "両対数では同じ倍率が同じ間隔になり、直線の傾きがべき指数です。"
            : "線形軸では同じ差が同じ間隔になり、べき乗の近似線は曲がります。"}
          実測範囲の外ではこの傾向が続くとは限りません。
        </>
      }
      dataTable={
        <DiagramDataTable
          title="各点の数値を読む"
          headers={["パラメータ数", "検証損失"]}
          rows={points.map((p) => [p.params, p.heldOutLoss.toFixed(6)])}
        />
      }
    >
      <svg viewBox="0 0 336 182" aria-hidden="true">
        <ChartAxis
          x={x}
          y={y}
          xTicks={
            log
              ? x
                  .ticks(4)
                  .filter(
                    (_, i, ticks) => i % Math.ceil(ticks.length / 4) === 0,
                  )
              : x.ticks(4)
          }
          yTicks={scaleLinear().domain(y.domain()).ticks(4)}
        />
        {curve && (
          <polyline
            points={curve}
            fill="none"
            strokeWidth="2"
            {...strokes.dashed}
          />
        )}
        {points.map((p) => (
          <circle
            key={p.params}
            cx={x(p.params)}
            cy={y(p.heldOutLoss)}
            r="4"
            fill={strokes.solid.stroke}
            data-testid="scaling-point"
            data-x={p.params}
            data-y={p.heldOutLoss}
          />
        ))}
      </svg>
      {fit && (
        <div className="diagram-result" role="status">
          傾き（指数）
          <b data-testid="scaling-exponent" data-value={fit.exponent}>
            {fit.exponent.toFixed(5)}
          </b>
          切片 {fit.intercept.toFixed(5)}
          <span>
            N を2倍にすると、近似した損失は {(2 ** fit.exponent).toFixed(3)}{" "}
            倍です。
          </span>
        </div>
      )}
    </DiagramFrame>
  );
}
