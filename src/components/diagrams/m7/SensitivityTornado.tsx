import { useState } from "react";
import { scaleLog } from "d3-scale";
import { sensitivity, type Metric } from "../../../numerics/design-comparisons";
import { waveMeta } from "../../../content/diagrams/wave1";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { strokes } from "../types";
const metrics = [
  ["gpuHours", "延べ GPU 時間"],
  ["wallClockHours", "実時間"],
  ["costUsd", "費用"],
] as const;
const x = scaleLog().base(2).domain([0.5, 2]).range([102, 306]);
export default function SensitivityTornado() {
  const [metric, set] = useState<Metric>("gpuHours");
  const { baseline, rows } = sensitivity(metric);
  return (
    <DiagramFrame
      meta={waveMeta(7, "sensitivity", "どの前提が見積もりを動かすか")}
      plotted={rows.flatMap((r) => [r.half, r.double])}
      legend={[
        { style: "solid", label: "入力 0.5×" },
        { style: "dashed", label: "入力 2×" },
      ]}
      controls={
        <div className="wave-buttons">
          {metrics.map(([key, label]) => (
            <button
              key={key}
              aria-pressed={metric === key}
              onClick={() => set(key)}
            >
              {label}
            </button>
          ))}
        </div>
      }
      dataTable={
        <DiagramDataTable
          headers={["因数", "入力 0.5×", "入力 2×"]}
          rows={rows.map((r) => [r.label, r.half + "×", r.double + "×"])}
        />
      }
      caption="出力倍率は対数目盛。N = 10億、D = 200億、100 TFLOP/s × 8 台、MFU 40%、2 USD/GPU時。1 因数だけ変更し、通信の影響による MFU の変化は除外。中央の点は変化なし。"
    >
      <div className="wave-readout" aria-live="polite">
        基準の{metrics.find((m) => m[0] === metric)![1]}{" "}
        {baseline.toLocaleString("ja-JP", { maximumFractionDigits: 2 })}{" "}
        {metric === "costUsd" ? "USD" : "h"}
      </div>
      <svg viewBox="0 0 330 224" aria-hidden="true">
        {[0.5, 1, 2].map((v) => (
          <g key={v}>
            <text textAnchor="middle" x={x(v)} y="20">
              {v}×
            </text>
            <path d={`M${x(v)} 28V218`} stroke="var(--color-ink-muted)" />
          </g>
        ))}
        {rows.map(({ label, half, double }, i) => (
          <g key={label} transform={`translate(5 ${48 + 38 * i})`}>
            <text y="5">{label}</text>
            <g transform="translate(-5 0)">
              {[half, double].map((v, j) => (
                <g key={j} transform={`translate(0 ${j ? 6 : -6})`}>
                  <path
                    d={`M${x(1)} 0H${x(v)}`}
                    strokeWidth="8"
                    {...(j ? strokes.dashed : strokes.solid)}
                  />
                  <circle
                    cx={x(v)}
                    r="4"
                    fill={j ? strokes.dashed.stroke : strokes.solid.stroke}
                  />
                </g>
              ))}
            </g>
          </g>
        ))}
      </svg>
    </DiagramFrame>
  );
}
