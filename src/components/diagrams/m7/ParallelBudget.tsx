import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { estimate } from "../../../numerics/lab-budget";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { strokes } from "../types";
import { baseline, example } from "./budget";
const meta = diagramMeta("M7-02");
export default function ParallelBudget() {
  const [gpus, setCount] = useState(example.gpus),
    [utilization, setUsage] = useState(example.utilization);
  const budget = estimate({ ...example, gpus, utilization });
  const hours = lessonValue("parallel", { hours: budget.gpuHours, gpus });
  const focus = useDiagramFocus({ diagramId: meta.id, mathId: "parallel" });
  const rows = [
    ["延べ GPU 時間", "h", budget.gpuHours, baseline.gpuHours],
    ["実時間", "h", hours, baseline.wallClockHours],
    ["費用", "USD", budget.costUsd, baseline.costUsd],
  ] as const;
  return (
    <DiagramFrame
      meta={meta}
      plotted={rows.map((r) => r[2])}
      legend={[
        { style: "solid", label: "選択中" },
        { style: "dashed", label: "基準 3台・50%" },
      ]}
      controls={
        <div className="diagram-inputs" {...focus}>
          <DiagramRange
            label="GPU 台数"
            min={1}
            max={12}
            value={gpus}
            onChange={setCount}
          />
          <DiagramRange
            label="稼働率（%）"
            min={10}
            max={100}
            step={5}
            value={utilization}
            onChange={setUsage}
          />
        </div>
      }
      caption="各行の破線を基準に比べます。稼働率が一定で仕事を均等に分けられる理想並列では、台数を倍にすると実時間は半分です。延べ GPU 時間と費用（1台1時間2ドル）は変わりません。"
    >
      <div aria-live="polite">
        {rows.map(([label, unit, value, base]) => (
          <div key={label}>
            <div className="diagram-result">
              {label}
              <b>
                {value.toFixed(2)} {unit}
              </b>
              基準 {base} {unit}
            </div>
            <svg viewBox="0 0 320 24" aria-hidden="true" width="100%">
              <path
                d={"M8 6h" + (304 * value) / Math.max(value, base)}
                strokeWidth="5"
                {...strokes.solid}
              />
              <path
                d={"M8 16h" + (304 * base) / Math.max(value, base)}
                strokeWidth="3"
                {...strokes.dashed}
              />
            </svg>
          </div>
        ))}
      </div>
    </DiagramFrame>
  );
}
