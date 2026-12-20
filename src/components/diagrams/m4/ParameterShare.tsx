import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { GPT2_SMALL, blockParams, countParams } from "../../../numerics/gpt";
import { inspectGpt } from "../../../numerics/lab-gpt";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { strokes } from "../types";
const {
  contextLength: T,
  dModel: d,
  numHeads: h,
  numLayers: L,
  vocabSize: V,
} = GPT2_SMALL;
const block = blockParams(GPT2_SMALL);
const format = (n: number) => n.toLocaleString("ja-JP");
export default function ParameterShare() {
  const [tied, setTied] = useState(true);
  const { total } = inspectGpt({ B: 1, T, d, h, L, V }, tied);
  const { wte, wpe, lnF, lmHead } = countParams({
    ...GPT2_SMALL,
    tieWeights: tied,
  });
  const counts = [
    wte + wpe,
    block.attention * L,
    block.mlp * L,
    lmHead,
    block.norm * L + lnF,
  ];
  const labels = ["埋め込み", "Attention", "MLP", "出力層", "正規化"];
  const styles = [
    strokes.solid,
    strokes.dashed,
    strokes.dotted,
    strokes.heavy,
    { stroke: "var(--color-ink)" },
  ];
  return (
    <DiagramFrame
      meta={diagramMeta("M4-03")}
      plotted={[...counts, total]}
      legend={[
        { style: "solid", label: "埋め込み" },
        { style: "dashed", label: "Attention" },
        { style: "dotted", label: "MLP" },
        { style: "heavy", label: "出力層" },
      ]}
      controls={
        <button
          type="button"
          role="switch"
          aria-label="図の重み共有"
          aria-checked={tied}
          onClick={() => setTied(!tied)}
        >
          重み共有 {tied ? "ON" : "OFF"}
        </button>
      }
      caption={
        <span aria-live="polite">
          GPT-2 small の全 {L} 層を含みます。
          {tied ? "単語の表を出力にも使い、" : "出力専用の表を持つため、"}
          {format(wte)} 個の重みを{tied ? "節約します。" : "追加します。"}
        </span>
      }
      dataTable={
        <DiagramDataTable
          headers={["構成", "パラメータ数"]}
          rows={counts.map((n, i) => [labels[i]!, format(n)])}
        />
      }
    >
      <div className="diagram-result">
        合計<b>{format(total)} 個</b>
      </div>
      <svg viewBox="0 0 320 226" aria-hidden="true">
        {counts.map((n, i) => {
          const offset = counts.slice(0, i).reduce((a, b) => a + b, 0);
          const style = styles[i]!;
          return (
            <g key={i}>
              <rect
                x={10 + (300 * offset) / total}
                y="12"
                width={(300 * n) / total}
                height="56"
                fill={style.stroke}
                fillOpacity=".22"
              />
              <path
                d={`M${10 + (300 * offset) / total} 68h${(300 * n) / total}`}
                strokeWidth="3"
                {...style}
              />
              <g transform={`translate(10 ${95 + 28 * i})`}>
                <path d="M0 0H24" strokeWidth="3" {...style} />
                <text x="34" y="5">
                  {labels[i]}
                </text>
                <text x="300" y="5" textAnchor="end">
                  {((100 * n) / total).toFixed(2)}%
                </text>
              </g>
            </g>
          );
        })}
      </svg>
    </DiagramFrame>
  );
}
