import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { attentionTrace } from "../../../numerics/attention";
import { matrixFromRows, matrixToRows } from "../../../numerics/matrix";
import { calculateExample } from "../../../numerics/examples";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramStepper } from "../DiagramStepper";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { useDiagramStep } from "../hooks/useDiagramStep";
import { MatrixGrid } from "../primitives/MatrixGrid";
import { DiagramDataTable } from "../DiagramDataTable";

const meta = diagramMeta("M3-01");
const q = [
    [1, 0, 0, 0],
    [1, 1, 1, 1],
  ],
  k = [
    [2, 0, 1, 1],
    [0, 0, 0, 0],
  ],
  v = [[8], [4]];
const { raw, scaled, masked, weights, output } = attentionTrace(
  matrixFromRows(q),
  matrixFromRows(k),
  matrixFromRows(v),
  { causal: true },
);
const stages = [raw, scaled, masked, weights, output].map(matrixToRows);
const labels = ["内積", "縮小", "因果マスク", "Softmax", "V の集約"];
const show = (x: number) =>
  Number.isFinite(x) ? String(Number(x.toPrecision(4))) : "−∞";
export default function AttentionSteps() {
  const [i, setI] = useState(1),
    [j, setJ] = useState(0);
  const player = useDiagramStep(labels);
  const { step } = player;
  const focus = useDiagramFocus({
    diagramId: meta.id,
    mathId: step === 0 ? "dot" : step === 1 ? "scale" : "attention",
    step: [1, 1, undefined, 1, 2][step],
    notationId: step === 4 ? "V" : step === 1 ? "d_k" : "K",
  });
  const rows = stages[step]!,
    col = step === 4 ? 0 : j;
  const { score } = calculateExample("dot-product", { q: q[i], k: k[j] });
  const w = stages[3]![i]!;
  const explanation = [
    q[i]!.map((a, b) => a + " × " + k[j]![b]).join(" + ") + " = " + score,
    score + " ÷ √" + q[i]!.length + " = " + stages[1]![i]![j],
    j > i
      ? "未来の列です。点数を −∞ に置き換えます。"
      : "現在または過去の列なので、点数を残します。",
    "行ごとに指数を合計で割ります。" + w.map(show).join(" + ") + " ≈ 1",
    w.map((a, b) => show(a) + " × " + v[b]![0]).join(" + ") +
      " ≈ " +
      show(output.data[i]!),
  ];
  return (
    <DiagramFrame
      meta={meta}
      plotted={rows.flat().filter(Number.isFinite)}
      legend={[
        { style: "solid", label: step === 4 ? "出力" : "選択した交点" },
        ...(step === 4
          ? []
          : [{ style: "dashed" as const, label: "同じ問いの行" }]),
      ]}
      controls={
        <div {...focus}>
          <div className="diagram-inputs">
            <label>
              Q の行{" "}
              <select value={i} onChange={(e) => setI(+e.target.value)}>
                {q.map((r, n) => (
                  <option key={n} value={n}>
                    {n + 1} [{r.join(", ")}]
                  </option>
                ))}
              </select>
            </label>
            <label>
              K の行{" "}
              <select value={j} onChange={(e) => setJ(+e.target.value)}>
                {k.map((r, n) => (
                  <option key={n} value={n}>
                    {n + 1} [{r.join(", ")}]
                  </option>
                ))}
              </select>
            </label>
          </div>
          <DiagramStepper {...player} />
        </div>
      }
      caption={<span aria-live="polite">{explanation[step]}</span>}
      dataTable={
        <DiagramDataTable
          title={"Q" + (i + 1) + " の計算過程"}
          headers={["手順", "K1", "K2", "出力"]}
          rows={stages.map((r, n) => [
            labels[n]!,
            ...(n === 4
              ? ["", "", show(output.data[i]!)]
              : [...r[i]!.map(show), ""]),
          ])}
        />
      }
    >
      <div className="diagram-result">
        {labels[step]}
        <b>
          {step === 4
            ? "出力[" + (i + 1) + "]"
            : "[Q" + (i + 1) + ", K" + (j + 1) + "]"}{" "}
          = {show(rows[i]![col]!)}
        </b>
      </div>
      <div
        className="diagram-matrix"
        style={{ maxWidth: rows[0]!.length * 116 }}
      >
        <MatrixGrid
          id={meta.id}
          rows={rows.map((row) =>
            row.map((n) => (Number.isFinite(n) ? n : null)),
          )}
          selected={i}
          column={col}
        />
      </div>
      <div className="diagram-result">
        {step === 4
          ? "各行が一つの出力です。"
          : step === 2
            ? "× は未来の位置です。点数を −∞ にします。"
            : "行は Q、列は K に対応します。"}
      </div>
    </DiagramFrame>
  );
}
