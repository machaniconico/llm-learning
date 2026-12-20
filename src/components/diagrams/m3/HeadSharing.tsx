import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { attentionLabConfig } from "../../../numerics/lab-attention";
import { attentionShapeTrace } from "../../../numerics/attention";
import { kvCacheBytes, formatBytesIEC } from "../../../numerics/cost-models";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { strokes } from "../types";
const variants = (["mha", "gqa", "mqa"] as const).map((variant) => {
  const config = attentionLabConfig(variant);
  const shapes = attentionShapeTrace(config);
  return {
    name: variant.toUpperCase(),
    q: shapes.find((r) => r.name === "q")!.shape[1]!,
    kv: shapes.find((r) => r.name === "k")!.shape[1]!,
    bytes: kvCacheBytes(config, config),
  };
});
export default function HeadSharing() {
  const [index, setIndex] = useState(1);
  const { q, kv, bytes, name } = variants[index]!;
  const base = variants[0]!.bytes;
  const x = (i: number, n: number) => 10 + (300 * (i + 0.5)) / n;
  return (
    <DiagramFrame
      meta={diagramMeta("M3-03")}
      plotted={[q, kv, bytes, base - bytes]}
      legend={[
        { style: "solid", label: "Q ヘッド" },
        { style: "dashed", label: "保存する KV" },
      ]}
      controls={
        <label>
          共有方式{" "}
          <select value={index} onChange={(e) => setIndex(+e.target.value)}>
            {variants.map((v, n) => (
              <option key={v.name} value={n}>
                {v.name}
              </option>
            ))}
          </select>
        </label>
      }
      caption={
        <span aria-live="polite">
          32層、1系列、8192位置、fp16 で比べます。{name} では Q が {q / kv}{" "}
          個ごとに KV を1組使います。MHA からの削減量は{" "}
          {formatBytesIEC(base - bytes)} です。
        </span>
      }
      dataTable={
        <DiagramDataTable
          headers={["方式", "KV 数", "容量"]}
          rows={variants.map((r) => [r.name, r.kv, formatBytesIEC(r.bytes)])}
        />
      }
    >
      <svg viewBox="0 0 320 166" aria-hidden="true">
        <text x="10" y="18">
          Q × {q}
        </text>
        {Array.from({ length: q }, (_, i) => (
          <g key={i}>
            <line
              x1={x(i, q)}
              y1="35"
              x2={x(Math.floor((i * kv) / q), kv)}
              y2="96"
              stroke="var(--color-ink-muted)"
            />
            <circle cx={x(i, q)} cy="35" r="3.5" fill={strokes.solid.stroke} />
          </g>
        ))}
        {Array.from({ length: kv }, (_, i) => (
          <rect
            key={i}
            x={x(i, kv) - 3.5}
            y="92"
            width="7"
            height="12"
            fill="var(--color-diagram-stage)"
            strokeWidth="2"
            {...strokes.dashed}
          />
        ))}
        <text x="10" y="128">
          KV × {kv}
        </text>
        <text textAnchor="end" x="310" y="128">
          {formatBytesIEC(bytes)}
        </text>
        <path
          d="M10 148H310"
          stroke="var(--color-diagram-track)"
          strokeWidth="12"
        />
        <path
          d={"M10 148h" + (300 * bytes) / base}
          strokeWidth="12"
          {...strokes.dashed}
        />
      </svg>
    </DiagramFrame>
  );
}
