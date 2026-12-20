import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { pairedCounts } from "../../../numerics/stats";
import { compareModels } from "../../../numerics/lab-statistics";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
const meta = diagramMeta("M8-02");
const a = Array.from({ length: 20 }, (_, i) => Number(i < 10));
export default function PairedTable() {
  const [onlyA, setA] = useState(1),
    [onlyB, setB] = useState(3);
  const b = a.map((correct, i) =>
    Number(correct ? i >= onlyA : i < 10 + onlyB),
  );
  const { n11, n10, n01, n00 } = pairedCounts(a, b);
  const total = n10 + n01;
  const result = total ? compareModels(a, b).matched : null;
  return (
    <DiagramFrame
      meta={meta}
      plotted={[n11, n10, n01, n00]}
      legend={[
        { style: "solid", label: "一致" },
        { style: "dashed", label: "不一致（検定に使用）" },
      ]}
      controls={
        <div className="diagram-inputs">
          <DiagramRange
            label="A だけ正解"
            min={0}
            max={10}
            value={onlyA}
            onChange={setA}
          />
          <DiagramRange
            label="B だけ正解"
            min={0}
            max={10}
            value={onlyB}
            onChange={setB}
          />
        </div>
      }
      caption="同じ20問で A は10問正解。B の正誤を変え、片方だけが正解した件数を比べます。両方のつまみを 0 にすると検定できない理由が分かります。"
    >
      <table className="diagram-paired" aria-label="同一設問に対する正誤の件数">
        <thead>
          <tr>
            <th scope="col">20問</th>
            <th scope="col">B 正解</th>
            <th scope="col">B 誤答</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">A 正解</th>
            <td>n11 = {n11}</td>
            <td data-mismatch>n10 = {n10}</td>
          </tr>
          <tr>
            <th scope="row">A 誤答</th>
            <td data-mismatch>n01 = {n01}</td>
            <td>n00 = {n00}</td>
          </tr>
        </tbody>
      </table>
      <div className="diagram-result" aria-live="polite">
        不一致 {total} 件
        {result ? (
          <b>
            ({n10} − {n01})² / {total} = {result.statistic.toFixed(3)}
          </b>
        ) : (
          <strong>分母が 0 のため検定できません。</strong>
        )}
      </div>
    </DiagramFrame>
  );
}
