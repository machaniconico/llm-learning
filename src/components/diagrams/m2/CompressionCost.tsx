import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramFrame } from "../DiagramFrame";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { strokes } from "../types";
const meta = diagramMeta("M2-03");
const rows = [0, 1, 2].map((merges) => {
  const input = { text: "abab", merges };
  const v = lessonValue("vocabulary", input),
    ratio = lessonValue("compression", input);
  return {
    v,
    ratio,
    length: 4 / ratio,
    size: lessonValue("embedding", { v, d: 8 }),
  };
});
export default function CompressionCost() {
  const [step, setStep] = useState(1);
  const { v, ratio, length, size } = rows[step]!;
  const focus = useDiagramFocus({
    diagramId: meta.id,
    mathId: "compression",
  });
  return (
    <DiagramFrame
      meta={meta}
      plotted={[length, ratio, v, size]}
      legend={[
        { style: "solid", label: "系列長（個）" },
        { style: "dashed", label: "追加の重み（個）" },
      ]}
      controls={
        <div className="diagram-inputs" {...focus}>
          <label>
            結合回数<output>{step}</output>
            <input
              type="range"
              min="0"
              max="2"
              value={step}
              onChange={(e) => setStep(+e.target.value)}
            />
          </label>
        </div>
      }
      caption={
        <span aria-live="polite">
          abab の4バイトを {length} 個で表し、1個あたり {ratio}{" "}
          バイトです。幅8の表には {v} × 8 = {size} 個の重みが必要です。
        </span>
      }
    >
      <svg viewBox="0 0 320 176" aria-hidden="true">
        {rows.map((r, i) => (
          <g key={i} transform={`translate(0 ${i * 58 + 2})`}>
            {i === step && (
              <rect
                x="2"
                width="316"
                height="54"
                rx="4"
                fill="var(--color-recessed)"
                stroke="var(--color-ink)"
              />
            )}
            <text x="12" y="32">
              {i} 回
            </text>
            {[r.length, r.size - rows[0]!.size].map((n, j) => (
              <g key={j} transform={`translate(62 ${17 + j * 21})`}>
                <path
                  d="M0 0H200"
                  stroke="var(--color-diagram-track)"
                  strokeWidth="8"
                />
                <path
                  d={"M0 0h" + (200 * n) / (j ? 16 : 4)}
                  strokeWidth="8"
                  {...(j ? strokes.dashed : strokes.solid)}
                />
                <text x="244" y="5" textAnchor="end">
                  {j ? "+" : ""}
                  {n}
                </text>
              </g>
            ))}
          </g>
        ))}
      </svg>
    </DiagramFrame>
  );
}
