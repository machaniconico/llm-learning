import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { probabilities } from "../../../numerics/sampling";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { DiagramDataTable } from "../DiagramDataTable";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { ProbabilityBars, candidate, percent } from "./ProbabilityBars";
const meta = diagramMeta("M6-01");
const scores = [2, 0],
  base = probabilities(scores, 1, 0, 1);
export default function Temperature() {
  const [t, setT] = useState(2);
  const values = probabilities(scores, t, 0, 1);
  const first =
    t === 0 ? values[0]! : lessonValue("temperature", { scores, t });
  const focus = useDiagramFocus({ diagramId: meta.id, mathId: "temperature" });
  return (
    <DiagramFrame
      meta={meta}
      plotted={[...base, ...values]}
      legend={[
        { style: "solid", label: "選択した温度" },
        { style: "dashed", label: "基準 T = 1" },
      ]}
      controls={
        <div className="diagram-inputs" {...focus}>
          <DiagramRange
            label="温度 T"
            value={t}
            min={0}
            max={4}
            step={0.1}
            onChange={setT}
          />
        </div>
      }
      caption={
        t === 0
          ? "T = 0 では割り算をせず、最高点の候補を選びます。"
          : "温度を上げると得点差の影響が弱まり、2つの確率はそれぞれ50%に近づきます。"
      }
      dataTable={
        <DiagramDataTable
          headers={["候補", "基準", "選択時"]}
          rows={values.map((v, i) => [
            candidate(i),
            percent(base[i]!),
            percent(v),
          ])}
        />
      }
    >
      <div className="diagram-result">
        得点 A = 2、B = 0<b aria-live="polite">A {percent(first)}</b>
      </div>
      <ProbabilityBars order={[0, 1]} values={values} reference={base} />
    </DiagramFrame>
  );
}
