import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { samplingTrace } from "../../../numerics/sampling";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { DiagramStepper } from "../DiagramStepper";
import { DiagramDataTable } from "../DiagramDataTable";
import { useDiagramStep } from "../hooks/useDiagramStep";
import { TokenStrip } from "../primitives/TokenStrip";
import { ProbabilityBars, candidate, percent } from "./ProbabilityBars";
const meta = diagramMeta("M6-02");
const logits = [0, 2, -1, 1, 0.5, -2.5];
const ids = logits.map((_, i) => i);
export default function CandidateSelection() {
  const [k, setK] = useState(4),
    [p, setP] = useState(0.8);
  const steps = useDiagramStep(["確率順", "Top-k", "累積確率", "再正規化"]);
  const { step } = steps;
  const trace = samplingTrace(logits, 1, k, p);
  const {
    ranked,
    afterTemperature,
    afterTopK,
    topKOrder,
    cumulative,
    excludedByK,
    excludedByP,
    afterTopP,
  } = trace;
  const sums = ids.map((i) => cumulative[topKOrder.indexOf(i)] ?? 0);
  const excluded = [
    [],
    excludedByK,
    [...excludedByK, ...excludedByP],
    [...excludedByK, ...excludedByP],
  ][step]!;
  const values = [afterTemperature, afterTopK, sums, afterTopP][step]!;
  const kept = ranked.filter((i) => !excluded.includes(i));
  const captions = [
    "温度1で得点を確率に変え、高い順に並べます。",
    k === 0
      ? "k = 0 では全候補を残します。"
      : "上位 " + k + " 個を残し、その確率の和で割り直します。",
    "上から足し、累積が p に達する候補まで残します。破線の棒は打ち切り後の累積です。",
    "残った候補の確率をその合計で割り、和を1に戻します。",
  ];
  return (
    <DiagramFrame
      meta={meta}
      plotted={values}
      legend={
        step === 2
          ? [
              { style: "solid", label: "累積確率" },
              { style: "dashed", label: "打ち切り後" },
              { style: "heavy", label: "しきい値 p" },
            ]
          : [{ style: "solid", label: "選択確率" }]
      }
      controls={
        <>
          <DiagramStepper {...steps} />
          <div className="diagram-inputs">
            <DiagramRange
              label="Top-k"
              min={0}
              max={logits.length}
              value={k}
              onChange={setK}
            />
            <DiagramRange
              label="Top-p"
              min={0.05}
              max={1}
              step={0.05}
              value={p}
              onChange={setP}
            />
          </div>
        </>
      }
      caption={captions[step]}
      dataTable={
        <DiagramDataTable
          headers={["候補・得点", "確率", "Top-p 判定時の累積"]}
          rows={ranked.map((i) => [
            candidate(i) + " " + logits[i],
            percent(
              (step === 0
                ? afterTemperature
                : step === 3
                  ? afterTopP
                  : afterTopK)[i]!,
            ),
            step >= 2 && !excludedByK.includes(i)
              ? percent(sums[i]!)
              : "対象外",
          ])}
        />
      }
    >
      <div className="diagram-result" aria-live="polite">
        残る候補
        <b>
          {kept.length} / {logits.length}
        </b>
      </div>
      <TokenStrip tokens={kept.map(candidate)} />
      <ProbabilityBars
        values={values}
        order={ranked}
        excluded={excluded}
        threshold={step === 2 ? p : undefined}
      />
    </DiagramFrame>
  );
}
