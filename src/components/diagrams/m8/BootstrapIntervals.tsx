import { diagramMeta } from "../../../content/diagrams/catalog";
import { bootstrapTrace } from "../../../numerics/stats";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { DiagramStepper } from "../DiagramStepper";
import { useDiagramStep } from "../hooks/useDiagramStep";
import { IntervalPlot } from "../primitives/IntervalPlot";
const meta = diagramMeta("M8-03");
const config = {
  n: 20,
  trueP: 0.5,
  simulations: 12,
  resamples: 500,
  confidence: 0.95,
  seed: 7,
};
const trace = bootstrapTrace(config);
const stages = [1, 4, config.simulations];
export default function BootstrapIntervals() {
  const stepper = useDiagramStep(stages.map((n) => n + " 標本"));
  const rows = trace.intervals.slice(0, stages[stepper.step]);
  const hits = rows.filter((i) => i.covered).length;
  const coverage =
    rows.length === config.simulations ? trace.coverage : hits / rows.length;
  return (
    <DiagramFrame
      meta={meta}
      plotted={rows.flatMap((i) => [i.lower, i.mean, i.upper])}
      legend={[
        { style: "solid", label: "真値を含む" },
        { style: "dashed", label: "外れる" },
        { style: "dotted", label: "真値 50%" },
      ]}
      controls={<DiagramStepper {...stepper} />}
      caption="真の正答率 50% から毎回20問を取り、各標本から20問ずつ500回復元抽出します。点は元の正答率、線は復元抽出した正答率の中央95%です。乱数種は 7 で固定。少数の試行では被覆率が95%からずれることがあります。"
      dataTable={
        <DiagramDataTable
          headers={["標本", "下限", "正答率", "上限", "被覆"]}
          rows={rows.map((r, i) => [
            i + 1,
            r.lower.toFixed(3),
            r.mean,
            r.upper.toFixed(3),
            r.covered ? "あり" : "なし",
          ])}
        />
      }
    >
      <div className="diagram-result" aria-live="polite">
        真値を含む区間 {hits} / {rows.length}
        <b>被覆率 {(coverage * 100).toFixed(1)}%</b>
      </div>
      <IntervalPlot
        reference={config.trueP}
        domain={[0, 1]}
        labels={rows.map((_, i) => "標本 " + (i + 1))}
        intervals={rows.map((r) => ({
          low: r.lower,
          estimate: r.mean,
          high: r.upper,
        }))}
      />
    </DiagramFrame>
  );
}
