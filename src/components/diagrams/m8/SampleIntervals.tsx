import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { lessonValue } from "../../../numerics/lesson-math";
import { studyError } from "../../../numerics/lab-statistics";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { DiagramDataTable } from "../DiagramDataTable";
import { IntervalPlot } from "../primitives/IntervalPlot";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
const meta = diagramMeta("M8-01");
const p = 0.5;
export default function SampleIntervals() {
  const [n, setN] = useState(100);
  const { counts, errors } = studyError(n, p);
  const intervals = counts.map((size) => {
    const w = lessonValue("margin", { p, n: size });
    return { low: p - w, estimate: p, high: p + w };
  });
  const focus = useDiagramFocus({
    diagramId: meta.id,
    mathId: "margin",
    notationId: "SE",
  });
  return (
    <DiagramFrame
      meta={meta}
      plotted={intervals.flatMap((i) => [i.low, i.estimate, i.high])}
      legend={[{ style: "solid", label: "95% 信頼区間（正規近似）" }]}
      controls={
        <div className="diagram-inputs" {...focus}>
          <DiagramRange
            label="標本数 n（問）"
            min={20}
            max={400}
            step={10}
            value={n}
            onChange={setN}
          />
        </div>
      }
      caption="点は正答率 50%、線はその左右に 1.96 SE ずつ広げた区間です。上から n、2n、4n 問。幅は 1/√n に比例し、4倍の問題数で半分になります。"
      dataTable={
        <DiagramDataTable
          headers={["問題数", "SE", "下限", "上限"]}
          rows={intervals.map(({ low, high }, i) => [
            counts[i]!,
            errors[i]!.toFixed(4),
            low.toFixed(3),
            high.toFixed(3),
          ])}
        />
      }
    >
      <div className="diagram-result" aria-live="polite">
        {n}問で SE = {errors[0]!.toFixed(4)}
        <b>
          {(intervals[0]!.low * 100).toFixed(1)}% 〜{" "}
          {(intervals[0]!.high * 100).toFixed(1)}%
        </b>
      </div>
      <IntervalPlot
        intervals={intervals}
        labels={counts.map((v) => v + "問")}
        domain={[0.25, 0.75]}
      />
    </DiagramFrame>
  );
}
