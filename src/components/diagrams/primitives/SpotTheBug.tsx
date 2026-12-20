import { useState } from "react";
import {
  spotQuestions,
  type BugModule,
  type Hotspot,
} from "../../../content/diagrams/spot-the-bug";
import { waveMeta } from "../../../content/diagrams/wave1";
import { DiagramDefs } from "../DiagramDefs";
import { DiagramFrame } from "../DiagramFrame";
import { strokes } from "../types";

function neighbor(spots: Hotspot[], origin: Hotspot, key: string) {
  const horizontal = key === "ArrowRight" || key === "ArrowLeft";
  const sign = key === "ArrowRight" || key === "ArrowDown" ? 1 : -1;
  const score = (s: Hotspot) => {
    const dx = s.x - origin.x,
      dy = s.y - origin.y;
    const along = sign * (horizontal ? dx : dy),
      across = Math.abs(horizontal ? dy : dx);
    // Ignore nodes outside the 90-degree cone in the requested direction.
    return along > 0 && across <= along ? along + across : Infinity;
  };
  return spots.reduce((best, s) => (score(s) < score(best) ? s : best), origin);
}

export default function SpotTheBug({ module }: { module: BugModule }) {
  const [selected, select] = useState<Hotspot>();
  const { prompt, spots, answer, explanation } = spotQuestions[module];
  const meta = waveMeta(module, "spot", "どこがおかしい？");
  const matrix = module === 3 || module === 6;
  const width = matrix ? 72 : 118;
  const correct = selected?.id === answer;
  const axes = module === 3 ? ["Q", "K"] : ["t", "P"];
  return (
    <div data-testid="spot-the-bug">
      <DiagramFrame
        meta={meta}
        legend={[
          { style: "solid", label: "正解" },
          { style: "dashed", label: "再確認" },
        ]}
        controls={
          <button type="button" onClick={() => select(undefined)}>
            リセット
          </button>
        }
        caption="任意演習。習得判定には影響しません。クリック、または Tab・矢印キーで移動して Enter・Space で選択できます。"
      >
        <p className="spot-prompt">{prompt}</p>
        <svg
          viewBox={`0 0 300 ${module === 4 ? 316 : matrix ? 214 : 236}`}
          role="group"
          aria-label={prompt}
          textAnchor="middle"
        >
          <DiagramDefs id={meta.id} />
          {matrix ? (
            <g aria-hidden="true">
              {[1, 2, 3].map((n, i) => (
                <g key={n}>
                  <text x={90 + 82 * i} y="18">
                    {axes[1]}
                    {n}
                  </text>
                  <text x="26" y={61 + 62 * i}>
                    {axes[0]}
                    {n}
                  </text>
                </g>
              ))}
            </g>
          ) : (
            <g
              fill="none"
              strokeWidth="2"
              {...strokes.solid}
              markerEnd={`url(#${meta.id}-solid)`}
              aria-hidden="true"
            >
              <path d="M150 60V74H78V90" />
              <path
                d={module === 1 ? "M150 60V74H222V90" : "M150 60V74H222V131"}
              />
              {module === 4 && <path d="M78 142V172" />}
              <path
                d={module === 1 ? "M78 142V158H150V174" : "M78 224V240H150V254"}
              />
              <path
                d={
                  module === 1 ? "M222 142V158H150V174" : "M222 183V240H150V254"
                }
              />
            </g>
          )}
          {spots.map((s) => {
            const active = selected === s;
            const [row, column] = s.id.split("-");
            const skip = s.id === "skip";
            const name = matrix
              ? `${axes[0]}${row} ${axes[1]}${column} ${s.label}`
              : skip
                ? "残差経路、中央に空白"
                : s.label + " " + (s.detail ?? "");
            return (
              <g
                key={s.id}
                role="button"
                tabIndex={0}
                aria-label={name}
                aria-pressed={active}
                data-spot={s.id}
                transform={`translate(${s.x} ${s.y})`}
                onClick={() => select(s)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    select(s);
                  }
                  if (e.key.startsWith("Arrow")) {
                    e.preventDefault();
                    const next = neighbor(spots, s, e.key);
                    e.currentTarget.ownerSVGElement
                      ?.querySelector<SVGGElement>(`[data-spot="${next.id}"]`)
                      ?.focus();
                  }
                }}
              >
                <rect
                  x={-width / 2}
                  y="-26"
                  width={width}
                  height="52"
                  rx="5"
                  fill="var(--color-recessed)"
                  strokeWidth={active ? 3 : 1}
                  {...(active
                    ? strokes[correct ? "solid" : "dashed"]
                    : { stroke: "var(--color-ink-muted)" })}
                />
                {skip && (
                  <path
                    d="M0 -26V-9M0 9V26"
                    {...strokes.solid}
                    strokeWidth="2"
                  />
                )}
                <text x={skip ? -28 : 0} y={s.detail ? -4 : 5}>
                  {s.label}
                </text>
                {s.detail && <text y="17">{s.detail}</text>}
              </g>
            );
          })}
        </svg>
        <div className="wave-readout" aria-live="polite" aria-atomic="true">
          {selected ? (
            <>
              <strong>
                {correct ? "正解" : "不正解"} · {selected.label}
              </strong>
              {correct ? explanation : selected.hint}
            </>
          ) : (
            "図の中から 1 か所を選んでください。"
          )}
        </div>
      </DiagramFrame>
    </div>
  );
}
