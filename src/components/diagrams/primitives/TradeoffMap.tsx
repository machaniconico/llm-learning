import { useState } from "react";
import { scaleLinear, scaleLog } from "d3-scale";
import { designPoints } from "../../../numerics/design-comparisons";
import { waveMeta } from "../../../content/diagrams/wave1";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { ChartAxis } from "./ChartAxis";
import { strokes } from "../types";

const kv = [
  "KV 容量 (MiB)",
  "独立 KV ヘッド数",
  "B=1、T=2048、16 層、h=8、d_k=64、各要素 2 B。容量は K と V の合計。共有を減らす自由度をヘッド数で表し、品質は別途評価します。",
] as const;
const axes = {
  2: [
    "埋め込み Vd (個)",
    "圧縮率 (byte/token)",
    "「banana banana banana」で学習と符号化。d=64、語彙は 256 バイト記号から開始。圧縮率はこの例に限ります。",
  ],
  3: kv,
  6: kv,
  7: [
    "N (十億パラメータ)",
    "D (十億トークン)",
    "両軸は対数。6ND ≈ 1.2 × 10²⁰ FLOPs の制約下で両方を増やす場合の境界。Chinchilla 型の目安 D/N ≈ 20 は中央の例で、損失の最適点はデータにも依存します。",
  ],
} as const;

export default function TradeoffMap({ module }: { module: keyof typeof axes }) {
  const [index, select] = useState(0),
    points = designPoints(module);
  const [horizontal, vertical, note] = axes[module],
    current = points[index]!;
  const scale = module === 7 ? scaleLog : scaleLinear;
  const xs = points.map((p) => p.x),
    ys = points.map((p) => p.y);
  const x = scale()
    .domain([Math.min(...xs), Math.max(...xs)])
    .range([50, 304]);
  const y = scale()
    .domain([Math.min(...ys), Math.max(...ys)])
    .range([184, 42]);
  const rows = points.map((p) => [p.label, p.x, Number(p.y.toFixed(3))]);
  return (
    <DiagramFrame
      meta={waveMeta(module, "tradeoff", "設計候補のパレート境界")}
      plotted={points.flatMap((p) => [p.x, p.y])}
      legend={[
        { style: "solid", label: "パレート境界" },
        { style: "dashed", label: "選択点の座標" },
      ]}
      controls={
        <div className="wave-buttons">
          {points.map((p, i) => (
            <button
              key={p.label}
              aria-pressed={i === index}
              onClick={() => select(i)}
            >
              {p.label}
            </button>
          ))}
        </div>
      }
      dataTable={
        <DiagramDataTable
          rows={rows}
          headers={["候補", horizontal, vertical]}
        />
      }
      caption={
        <>
          横軸は{module === 7 ? "大きい" : "小さい"}
          ほど、縦軸は大きいほど有利です。{note}
        </>
      }
    >
      <svg viewBox="0 0 350 240" aria-hidden="true">
        <text x="12" y="19">
          {vertical}
        </text>
        <ChartAxis
          tickGap={14}
          x={x}
          y={y}
          xTicks={module === 7 ? xs : undefined}
          yTicks={module === 7 ? ys : undefined}
        />
        <text x="178" y="230" textAnchor="middle">
          {horizontal}
        </text>
        <path
          d={`M50 ${y(current.y)}H${x(current.x)}V184`}
          fill="none"
          strokeWidth="2"
          {...strokes.dashed}
        />
        <polyline
          points={points.map((p) => x(p.x) + "," + y(p.y)).join(" ")}
          fill="none"
          strokeWidth="2"
          {...strokes.solid}
        />
        {points.map((p, i) => (
          <g key={p.label}>
            {(module === 3 || module === 6) && (
              <text
                textAnchor={i === points.length - 1 ? "end" : "start"}
                x={x(p.x) + (i === points.length - 1 ? -14 : 14)}
                y={y(p.y) + 4}
                paintOrder="stroke"
                stroke="var(--color-diagram-stage)"
                strokeWidth="4"
                fontSize="13"
              >
                {p.label}
              </text>
            )}
            <circle
              cx={x(p.x)}
              cy={y(p.y)}
              r={current === p ? 8 : 4}
              fill={
                current === p
                  ? "var(--color-diagram-stage)"
                  : strokes.solid.stroke
              }
              stroke={
                current === p ? strokes.dashed.stroke : strokes.solid.stroke
              }
              strokeWidth="3"
            />
          </g>
        ))}
      </svg>
      <div className="wave-readout" aria-live="polite">
        <strong>{current.label}</strong>
        {horizontal} = {current.x}
        <br />
        {vertical} = {Number(current.y.toFixed(3))}
      </div>
    </DiagramFrame>
  );
}
