import { useState } from "react";
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { diagramCatalog } from "../../../content/diagrams/catalog";
import { reuse } from "../../../numerics/autograd";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { ChartAxis } from "../primitives/ChartAxis";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { strokes } from "../types";

const [, , meta] = diagramCatalog;
const samples = Array.from({ length: 81 }, (_, i) => i / 20);
const curve = samples.map((t) => reuse(t).value);
const x = scaleLinear([0, 4], [34, 306]);
const y = scaleLinear([0, 20], [201, 15]);
const plot = line<number>()
  .x((t) => x(t))
  .y((_, i) => y(curve[i]!))(samples);
export default function TangentFiniteDiff() {
  const [a, setA] = useState(2);
  const [h, setH] = useState(0.5);
  const focus = useDiagramFocus({
    diagramId: meta.id,
    mathId: "central",
    notationId: "grad",
  });
  const { value, grad } = reuse(a);
  const left = reuse(a - h).value,
    right = reuse(a + h).value;
  const central = lessonValue("central", { a, h });
  const base = Math.max(0, a - value / grad);
  return (
    <DiagramFrame
      meta={meta}
      legend={[
        { style: "solid", label: "曲線 f(x)" },
        { style: "dashed", label: "割線" },
        { style: "dotted", label: "接線" },
      ]}
      plotted={[...curve, left, value, right, central, grad]}
      caption="この二次関数では、左右に同じ幅を取ると割線と接線は平行です。h を小さくすると、傾きは同じまま、2 本の線が近づきます。"
      controls={
        <div {...focus}>
          <div className="diagram-inputs">
            <label>
              入力 a <output>{a}</output>
              <input
                aria-label="入力 a"
                type="range"
                min="1"
                max="3"
                step="0.25"
                value={a}
                onChange={(e) => setA(e.currentTarget.valueAsNumber)}
              />
            </label>
            <label>
              刻み幅 h <output>{h}</output>
              <input
                aria-label="刻み幅 h"
                type="range"
                min="0.125"
                max="1"
                step="0.125"
                value={h}
                onChange={(e) => setH(e.currentTarget.valueAsNumber)}
              />
            </label>
          </div>
          <div className="diagram-result" aria-live="polite">
            <span>
              中心差分 <b>{central}</b>
            </span>
            <span>
              解析勾配 <b>{grad}</b>
            </span>
          </div>
          <div>
            接点での割線との高さの差 <b>{(left + right) / 2 - value}</b>
          </div>
        </div>
      }
      dataTable={
        <DiagramDataTable
          title="割線の両端と接点"
          headers={["位置", "x", "f(x)"]}
          rows={[
            ["左端", a - h, left],
            ["接点", a, value],
            ["右端", a + h, right],
          ]}
        />
      }
    >
      <svg viewBox="0 0 328 230" aria-hidden="true">
        <ChartAxis x={x} y={y} />
        <text x="42" y="30" fontSize="13">
          f(x)
        </text>
        <text x="318" y="217" fontSize="12">
          x
        </text>
        <path d={plot!} strokeWidth="2" fill="none" {...strokes.solid} />
        <line
          x1={x(base)}
          x2={x(4)}
          y1={y(0)}
          y2={y(value + grad * (4 - a))}
          {...strokes.dotted}
          strokeWidth="2.5"
        />
        <line
          x1={x(a - h)}
          x2={x(a + h)}
          y1={y(left)}
          y2={y(right)}
          {...strokes.dashed}
          strokeWidth="2.5"
        />
        {[
          [a - h, left],
          [a + h, right],
        ].map(([t, v]) => (
          <rect
            key={t}
            x={x(t!) - 3.5}
            y={y(v!) - 3.5}
            width="7"
            height="7"
            fill={strokes.dashed.stroke}
          />
        ))}
        <circle cx={x(a)} cy={y(value)} r="4" fill={strokes.dotted.stroke} />
      </svg>
    </DiagramFrame>
  );
}
