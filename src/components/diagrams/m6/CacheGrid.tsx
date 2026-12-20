import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { kvCacheOpCounts, kvSimulation } from "../../../numerics/sampling";
import { kvCacheBytes, formatBytesIEC } from "../../../numerics/cost-models";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { DiagramDataTable } from "../DiagramDataTable";
import { DiagramDefs } from "../DiagramDefs";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { strokes } from "../types";
const meta = diagramMeta("M6-03");
const layers = 32,
  dModel = 4096;
const perToken = kvCacheBytes(
  {
    variant: "mha",
    layers,
    dModel,
    numHeads: 32,
    headDim: 128,
    bytesPerElement: 2,
  },
  { batch: 1, seqLen: 1 },
);
export default function CacheGrid() {
  const [step, setStep] = useState(4);
  const { withoutCache, withCache, bytes } = kvSimulation(
    step,
    step,
    layers,
    dModel,
  );
  const rows = Array.from({ length: step }, (_, i) => kvCacheOpCounts(i + 1));
  const focus = useDiagramFocus({ diagramId: meta.id, mathId: "cached" });
  return (
    <DiagramFrame
      meta={meta}
      plotted={[withoutCache, withCache, bytes]}
      legend={[
        { style: "solid", label: "新規計算" },
        { style: "dashed", label: "保存済み KV を再利用" },
      ]}
      controls={
        <div className="diagram-inputs" {...focus}>
          <DiagramRange
            label="生成ステップ"
            min={1}
            max={8}
            value={step}
            onChange={setStep}
          />
        </div>
      }
      caption={
        <>
          各行は生成1回分です。比較するのは累計処理位置数で、Attention 全体の
          FLOPs は表しません。過去の KV を読む処理は残ります。MHA
          32層、幅4096、バッチ1、各要素2 B で、1位置あたり{" "}
          {formatBytesIEC(perToken)} を保存します。
        </>
      }
      dataTable={
        <DiagramDataTable
          headers={["回", "保存なし", "保存あり"]}
          title="累計処理位置数"
          rows={rows.map((r) => [r.withCache, r.withoutCache, r.withCache])}
        />
      }
    >
      <div className="diagram-result" aria-live="polite">
        累計処理位置数
        <b>
          {withoutCache} 対 {withCache}
        </b>
      </div>
      <svg viewBox="0 0 344 212" aria-hidden="true">
        <DiagramDefs id={meta.id} />
        <text x="32" y="22">
          保存なし
        </text>
        <text x="194" y="22">
          保存あり
        </text>
        {Array.from({ length: 8 - step }, (_, i) => (
          <path
            key={i}
            d={"M32 " + (42 + (step + i) * 21) + "h148m14 0h148"}
            stroke="var(--color-diagram-track)"
          />
        ))}
        {rows.map(({ withCache: n }) => (
          <g key={n} transform={"translate(0 " + (14 + n * 21) + ")"}>
            <text x="8" y="13">
              {n}
            </text>
            {[32, 194].map((x, side) =>
              Array.from({ length: n }, (_, j) => {
                const reuse = side === 1 && j < n - 1;
                return (
                  <rect
                    key={x + j}
                    x={x + 19 * j}
                    width="15"
                    height="15"
                    fill={reuse ? "url(#M6-03-hatch)" : strokes.solid.stroke}
                    {...(reuse ? strokes.dashed : strokes.solid)}
                  />
                );
              }),
            )}
          </g>
        ))}
      </svg>
      <div className="diagram-result">
        KV 保存容量<b>0 B 対 {formatBytesIEC(bytes)}</b>
      </div>
    </DiagramFrame>
  );
}
