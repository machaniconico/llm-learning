import { diagramCatalog } from "../../../content/diagrams/catalog";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramDefs } from "../DiagramDefs";
import { DiagramFrame } from "../DiagramFrame";
import { strokes } from "../types";
const [meta] = diagramCatalog;
export default function AreaDecomposition() {
  const a = 2;
  return (
    <DiagramFrame
      meta={meta}
      legend={[
        { style: "solid", label: "正方形 a²" },
        { style: "dashed", label: "帯 a × 1" },
      ]}
      caption={
        <>
          一辺が {a} の正方形に幅 1 の帯をつけると、面積は {a * a} ＋ {a} ＝{" "}
          {lessonValue("reuse-value", { a })} です。
        </>
      }
    >
      <svg
        viewBox="0 0 300 188"
        textAnchor="middle"
        role="img"
        aria-label="高さが等しい正方形と帯を横に並べた長方形"
      >
        <DiagramDefs id={meta.id} />
        <g fill="none" stroke="var(--color-ink-muted)">
          <path d="M40 34v-6h138v6m6 0v-6h66v6M32 40h-6v140h6" />
        </g>
        <text x="110" y="19">
          a = {a}
        </text>
        <text x="216" y="19">
          1
        </text>
        <text x="13" y="115">
          a
        </text>
        <rect
          x="40"
          y="40"
          width="140"
          height="140"
          fill={strokes.solid.stroke}
          fillOpacity=".10"
          strokeWidth="2"
          {...strokes.solid}
        />
        <rect
          x="181"
          y="40"
          width="70"
          height="140"
          fill={"url(#" + meta.id + "-hatch)"}
          fillOpacity=".55"
          strokeWidth="2"
          {...strokes.dashed}
        />
        <text x="110" y="116" fontSize="20" fill={strokes.solid.stroke}>
          a² = {a * a}
        </text>
        <rect
          x="187"
          y="95"
          width="58"
          height="30"
          fill="var(--color-diagram-stage)"
        />
        <text x="216" y="115" fill={strokes.dashed.stroke}>
          a = {a}
        </text>
      </svg>
    </DiagramFrame>
  );
}
