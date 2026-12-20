import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { useTrainingEvidence, TrainingEvidence } from "../../TrainingEvidence";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { SeriesPlot } from "../primitives/SeriesPlot";
const meta = diagramMeta("M5-03");
export default function TrainingComparison() {
  const { series, retry } = useTrainingEvidence(true);
  const [index, setIndex] = useState(0),
    [step, setStep] = useState(0);
  if (!series)
    return retry || <p role="status">訓練曲線を読み込んでいます。</p>;
  const losses = series.cases[index]!.record.losses;
  const length = Math.min(series.baseline.losses.length, losses.length);
  const reference = series.baseline.losses.slice(0, length),
    values = losses.slice(0, length);
  const current = Math.min(step, length - 1);
  const difference = (i: number) => values[i]! - reference[i]!;
  const delta = difference(current);
  const peak = values.reduce(
    (best, _, i) =>
      Math.abs(difference(i)) > Math.abs(difference(best)) ? i : best,
    0,
  );
  return (
    <DiagramFrame
      meta={meta}
      fixture={meta.slug}
      plotted={[...values, ...reference]}
      legend={[
        { style: "solid", label: "症例 " + (index + 1) },
        { style: "dashed", label: "基準" },
      ]}
      controls={
        <div className="diagram-inputs">
          <label>
            比較する症例
            <select value={index} onChange={(e) => setIndex(+e.target.value)}>
              {series.cases.map((_, i) => (
                <option key={i} value={i}>
                  症例 {i + 1}
                </option>
              ))}
            </select>
          </label>
          <DiagramRange
            label="訓練ステップ"
            min={0}
            max={length - 1}
            value={current}
            onChange={setStep}
          />
          <button type="button" onClick={() => setStep(peak)}>
            差の絶対値が最大の点へ
          </button>
        </div>
      }
      caption="横軸はステップ、縦軸は訓練損失です。縦線を動かして基準との差が広がる点を探しましょう。差が最大の時点より前に変化が始まっていることもあります。"
      dataTable={<TrainingEvidence series={series} index={index} />}
    >
      <SeriesPlot values={values} reference={reference} selected={current} />
      <div className="diagram-result" aria-live="polite">
        <span>
          症例 {index + 1}　{values[current]!.toPrecision(5)}
        </span>
        <span>基準　{reference[current]!.toPrecision(5)}</span>
        <b>
          差 {delta > 0 ? "+" : ""}
          {+delta.toPrecision(4)}
        </b>
      </div>
    </DiagramFrame>
  );
}
