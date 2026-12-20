import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { scaledDotProductAttention } from "../../../numerics/attention";
import { matrixToRows, zeros } from "../../../numerics/matrix";
import { DiagramFrame } from "../DiagramFrame";
import { MatrixGrid } from "../primitives/MatrixGrid";
import { DiagramDataTable } from "../DiagramDataTable";
const x = zeros(4, 1);
const grids = [true, false].map((causal) =>
  matrixToRows(scaledDotProductAttention(x, x, x, { causal }).weights),
);
const meta = diagramMeta("M3-02");
export default function MaskLeak() {
  const [index, setIndex] = useState(0),
    [row, setRow] = useState(1);
  const rows = grids[index]!;
  const leakage = grids.map((g) =>
    g[row]!.slice(row + 1).reduce((a, b) => a + b, 0),
  );
  return (
    <DiagramFrame
      meta={meta}
      plotted={rows.flat()}
      legend={[{ style: "dashed", label: "現在位置の行" }]}
      controls={
        <div className="diagram-inputs">
          <label>
            因果マスク{" "}
            <select value={index} onChange={(e) => setIndex(+e.target.value)}>
              <option value={0}>あり（正常）</option>
              <option value={1}>なし（異常）</option>
            </select>
          </label>
          <label>
            現在位置<output>{row + 1}</output>
            <input
              type="range"
              min="1"
              max="4"
              value={row + 1}
              onChange={(e) => setRow(+e.target.value - 1)}
            />
          </label>
        </div>
      }
      caption={
        <span aria-live="polite">
          全ての点数を0にそろえました。{row + 1}{" "}
          行目で未来に配る重みは、マスクありで {leakage[0]! * 100}%、なしで{" "}
          {leakage[1]! * 100}% です。
        </span>
      }
      dataTable={
        <DiagramDataTable
          headers={["位置", "1", "2", "3", "4"]}
          rows={rows.map((r, i) => [
            i + 1,
            ...r.map((n) => Number(n.toPrecision(4))),
          ])}
        />
      }
    >
      <div className="diagram-result">
        未来への重み<b>{leakage[index]! * 100}%</b>
      </div>
      <MatrixGrid id={meta.id} selected={row} rows={rows} />
    </DiagramFrame>
  );
}
