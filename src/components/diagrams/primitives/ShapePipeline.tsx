import { shapePipelines } from "../../../content/diagrams/shape-pipelines";
import { waveMeta, type ModuleNumber } from "../../../content/diagrams/wave1";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramStepper } from "../DiagramStepper";
import { useDiagramStep } from "../hooks/useDiagramStep";
import { strokes } from "../types";

function formatShape(shape: string) {
  if (shape === "()") return shape;
  return (
    "(" + shape.replaceAll(",", ", ") + (shape.includes(",") ? "" : ",") + ")"
  );
}
export default function ShapePipeline({ module }: { module: ModuleNumber }) {
  const steps = shapePipelines[module],
    state = useDiagramStep(steps.map((s) => s[0]));
  const [, formula, code, input, output, note] = steps[state.step]!;
  return (
    <DiagramFrame
      meta={waveMeta(module, "shape", "式から配列の軸を追う")}
      controls={<DiagramStepper {...state} />}
      legend={[
        { style: "solid", label: "同じ位置・サイズ" },
        { style: "dashed", label: "移動・変換・集約" },
      ]}
      caption={<>NumPy 形式の擬似コード。() はスカラー。{note}</>}
    >
      <svg viewBox="0 0 320 108" aria-hidden="true" textAnchor="middle">
        {[input, output].map((value, i) => {
          const axes = value.split(","),
            other = (i ? input : output).split(",");
          const widths = axes.map((a) => Math.max(37, a.length * 9 + 14));
          let left = (320 - widths.reduce((a, b) => a + b, 0)) / 2;
          return (
            <g key={i} transform={`translate(0 ${i * 66 + 3})`}>
              {axes.map((axis, j) => {
                const x = left,
                  width = widths[j]!;
                left += width;
                const same = other[j] === axis && axis !== "()";
                return (
                  <g key={j}>
                    <rect
                      x={x + 2}
                      width={width - 4}
                      height="36"
                      rx="4"
                      fill="var(--color-recessed)"
                      strokeWidth="2"
                      {...(same ? strokes.solid : strokes.dashed)}
                    />
                    <text x={x + width / 2} y="23">
                      {axis}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
        <path
          d="M160 44v19m-6-6 6 6 6-6"
          fill="none"
          strokeWidth="2"
          {...strokes.solid}
        />
      </svg>
      <div className="wave-readout" aria-live="polite" aria-atomic="true">
        <strong>{formula}</strong>
        <code>{code}</code>
        <span>
          {formatShape(input)} → {formatShape(output)}
        </span>
      </div>
    </DiagramFrame>
  );
}
