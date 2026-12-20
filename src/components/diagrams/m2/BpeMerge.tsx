import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { traceBpeStep, trainBpe } from "../../../numerics/bpe";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramStepper } from "../DiagramStepper";
import { useDiagramStep } from "../hooks/useDiagramStep";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { TokenStrip } from "../primitives/TokenStrip";
import { strokes } from "../types";

const meta = diagramMeta("M2-02");
export default function BpeMerge() {
  const [text, setText] = useState("abab");
  const player = useDiagramStep(
    trainBpe(text, text.length).map((pair) => pair.join(" + ")),
  );
  const {
    before,
    after,
    positions,
    frequencies,
    pair,
    vocabBefore,
    vocabAfter,
  } = traceBpeStep(text, player.step)!;
  const focus = useDiagramFocus({
    diagramId: meta.id,
    mathId: "vocabulary",
    step: 1,
  });
  const keys = [...frequencies.keys()];
  const x = (i: number, n: number) => ((i + 0.5) * 320) / n;
  return (
    <DiagramFrame
      meta={meta}
      plotted={[...before, ...after, vocabBefore, vocabAfter]}
      legend={[
        { style: "solid", label: "左の番号" },
        { style: "dashed", label: "右の番号" },
      ]}
      controls={
        <div {...focus}>
          <label>
            入力{" "}
            <select
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                player.move("Home");
              }}
            >
              <option>abab</option>
              <option>aaa</option>
              <option>bab</option>
            </select>
          </label>
          <DiagramStepper {...player} />
        </div>
      }
      caption={
        <span aria-live="polite">
          最多の組 ({pair.join(", ")}) は {frequencies.get(pair.join(","))}{" "}
          回出現します。左から重ならない {positions.length} か所を {vocabBefore}{" "}
          に置き換えると、列は {after.join("、")} になります。
        </span>
      }
    >
      <div className="diagram-result">
        隣接ペアと頻度
        <b>
          語彙 {vocabBefore} → {vocabAfter}
        </b>
      </div>
      <TokenStrip
        tokens={keys.map((k) => "(" + k + ") × " + frequencies.get(k))}
        selected={[keys.indexOf(pair.join(","))]}
      />
      <svg
        viewBox="0 0 320 120"
        textAnchor="middle"
        role="img"
        aria-label={before.join("、") + " から " + after.join("、")}
      >
        {before.map((_, i) => {
          const right = positions.includes(i - 1);
          const j = i - positions.filter((p) => p < i).length;
          return (
            <line
              key={i}
              x1={x(i, before.length)}
              y1="34"
              x2={x(j, after.length)}
              y2="86"
              strokeWidth="2"
              {...(right
                ? strokes.dashed
                : positions.includes(i)
                  ? strokes.solid
                  : { stroke: "var(--color-ink-muted)" })}
            />
          );
        })}
        {[before, after].map((seq, r) =>
          seq.map((id, i) => (
            <g
              key={r + "-" + i}
              transform={`translate(${x(i, seq.length)} ${r * 84 + 18})`}
            >
              <rect
                x="-30"
                y="-16"
                width="60"
                height="32"
                rx="4"
                fill="var(--color-recessed)"
                stroke={
                  id === vocabBefore
                    ? "var(--color-value)"
                    : "var(--color-border-strong)"
                }
              />
              <text y="5">{id}</text>
            </g>
          )),
        )}
      </svg>
    </DiagramFrame>
  );
}
