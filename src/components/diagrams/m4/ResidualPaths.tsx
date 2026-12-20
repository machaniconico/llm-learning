import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { gptShapeTrace } from "../../../numerics/gpt";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDefs } from "../DiagramDefs";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { strokes } from "../types";
const meta = diagramMeta("M4-02");
const shape = gptShapeTrace({
  batch: 1,
  seqLen: 3,
  dModel: 8,
  numHeads: 2,
  numLayers: 1,
  contextLength: 3,
  vocabSize: 256,
}).find((r) => r.name === "block0.resid1")!.shape;
const d = shape[2]!;
export default function ResidualPaths() {
  const [f, setF] = useState(-1),
    [h, setH] = useState(2);
  const sum = lessonValue("residual", { x: 3, f }),
    width = lessonValue("split", { d, h });
  const [mathId, setMathId] = useState("residual");
  const focus = useDiagramFocus({
    diagramId: meta.id,
    mathId,
    step: mathId === "residual" ? 1 : undefined,
  });

  return (
    <DiagramFrame
      meta={meta}
      plotted={[3, f, sum, h, width]}
      legend={[
        { style: "solid", label: "入力 x" },
        { style: "dashed", label: "変換 F" },
      ]}
      controls={
        <div className="diagram-inputs" {...focus}>
          <label onFocus={() => setMathId("residual")}>
            修正分 F<output>{f}</output>
            <input
              type="range"
              min="-3"
              max="3"
              value={f}
              onChange={(e) => setF(+e.target.value)}
            />
          </label>
          <label onFocus={() => setMathId("split")}>
            ヘッド数{" "}
            <select value={h} onChange={(e) => setH(+e.target.value)}>
              {[1, 2, 4, 8].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
        </div>
      }
      caption={
        <span aria-live="polite">
          入力の1成分を3とし、比較のため修正分を両側で同じ値に固定しました。加算結果は{" "}
          {sum} です。Pre-LN ではそのまま次へ渡し、Post-LN では加算後に幅 {d}{" "}
          全体を正規化します。
        </span>
      }
    >
      <svg
        viewBox="0 0 332 264"
        textAnchor="middle"
        role="img"
        aria-label="Pre-LN は変換前、Post-LN は残差の加算後に正規化する"
      >
        <DiagramDefs id={meta.id} />
        <path d="M166 4V250" stroke="var(--color-border-strong)" />
        {["Pre-LN", "Post-LN"].map((name, i) => (
          <g key={name} transform={`translate(${166 * i} 0)`}>
            <text x="83" y="20" fontWeight="bold">
              {name}
            </text>
            <text x="42" y="49">
              x = 3
            </text>
            <path
              d="M42 57V231"
              strokeWidth="4"
              {...strokes.solid}
              markerEnd="url(#M4-02-solid)"
            />
            <path
              d="M42 65H119V162H59"
              fill="none"
              strokeWidth="2"
              {...strokes.dashed}
              markerEnd="url(#M4-02-dashed)"
            />
            <circle cx="42" cy="65" r="5" fill={strokes.solid.stroke} />
            <circle
              cx="42"
              cy="162"
              r="16"
              fill="var(--color-recessed)"
              {...strokes.solid}
            />
            <text x="42" y="168" fontSize="20">
              +
            </text>
            <g transform={i ? "translate(42 202)" : "translate(119 88)"}>
              <rect
                x="-25"
                y="-14"
                width="50"
                height="28"
                fill="var(--color-recessed)"
                stroke="var(--color-ink)"
              />
              <text y="5">LN</text>
            </g>
            <rect
              x="83"
              y="112"
              width="72"
              height="30"
              rx="4"
              fill="var(--color-diagram-stage)"
              {...strokes.dashed}
            />
            <text x="119" y="132">
              F = {f}
            </text>
            <text x="42" y="252">
              {i ? "LN(x+F)" : sum}
            </text>
          </g>
        ))}
      </svg>
      <div className="diagram-result">
        加算する表 {shape.join(" × ")}
        <b>
          {h} 頭 × 幅 {width}
        </b>
      </div>
    </DiagramFrame>
  );
}
