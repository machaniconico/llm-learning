import { useState } from "react";
import { failurePairs } from "../../../content/diagrams/failure-pairs";
import { waveMeta, type ModuleNumber } from "../../../content/diagrams/wave1";
import { DiagramFrame } from "../DiagramFrame";
import { strokes } from "../types";
export default function BeforeAfterCard({ module }: { module: ModuleNumber }) {
  const { title, good, bad } = failurePairs[module],
    [selected, select] = useState(0);
  return (
    <DiagramFrame
      meta={waveMeta(module, "failure", title)}
      legend={[
        { style: "solid", label: "基準" },
        { style: "dashed", label: "要注意" },
      ]}
      caption="左右を選んで検証方法を比較。図は模式図です。"
    >
      <div className="wave-pair">
        {[good, bad].map(([label, path, result], i) => (
          <button
            key={label}
            type="button"
            aria-pressed={selected === i}
            onClick={() => select(i)}
          >
            <strong>{label}</strong>
            <svg
              viewBox="0 0 160 70"
              aria-hidden="true"
              fill="currentColor"
              textAnchor="middle"
              fontSize="16"
            >
              {module === 2 &&
                ["E3", "81", "82"].map((b, j) => (
                  <text key={b} x={28 + j * 52} y="40">
                    {b}
                  </text>
                ))}
              {module === 4 && (
                <text x={i ? 123 : 61} y={i ? 56 : 19}>
                  LN
                </text>
              )}
              {module === 5 && (
                <path
                  d="M50 6V62H115M50 22A40 40 0 0 1 90 62"
                  fill="none"
                  stroke="var(--color-ink-muted)"
                  strokeWidth="1.5"
                />
              )}
              {module === 7 &&
                (i ? ["Y"] : ["Y", "dX", "dW"]).map((term, j) => (
                  <text key={term} x={32 + 48 * j} y="41">
                    {term}
                  </text>
                ))}
              {module === 8 &&
                [12, 35, 58].map((y, j) => (
                  <g key={y}>
                    <text x="7" y={y + 5}>
                      {j + 1}
                    </text>
                    <text x="153" y={y + 5}>
                      {j + 1}
                    </text>
                  </g>
                ))}
              <path
                d={path}
                strokeWidth="3"
                fill="none"
                {...(i ? strokes.dashed : strokes.solid)}
              />
            </svg>
            {result}
          </button>
        ))}
      </div>
      <div className="wave-readout" aria-live="polite">
        {(selected ? bad : good)[3]}
      </div>
    </DiagramFrame>
  );
}
