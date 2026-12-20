import { diagramMeta } from "../../../content/diagrams/catalog";
import { CAPSTONE_DIVERGENCE_LIMIT as limit } from "../../../domain/assessment/capstone-schema";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramFrame } from "../DiagramFrame";
import { strokes } from "../types";

export const comparisonLegend = [
  { style: "solid", label: "見積もり" },
  { style: "dashed", label: "実測" },
  { style: "dotted", label: "境界（大きい値 ÷ " + limit + "）" },
] as const;
export function Comparison({ e, m }: { e: number; m: number }) {
  const max = Math.max(e, m);
  const boundary = 80 + 210 / limit;
  return (
    <svg viewBox="0 0 316 108" aria-hidden="true">
      <path d={"M" + boundary + " 8V78"} strokeWidth="2" {...strokes.dotted} />
      <text x={boundary} y="98" textAnchor="middle">
        {limit}倍境界
      </text>
      <text x="6" y="30">
        見積もり
      </text>
      <path
        d={"M80 24h" + 210 * (e / max)}
        strokeWidth="7"
        {...strokes.solid}
      />
      <text x="6" y="66">
        実測
      </text>
      <path
        d={"M80 60h" + 210 * (m / max)}
        strokeWidth="7"
        {...strokes.dashed}
      />
      <circle
        cx={80 + 210 * (e / max)}
        cy="24"
        r="4"
        fill={strokes.solid.stroke}
      />
      <circle
        cx={80 + 210 * (m / max)}
        cy="60"
        r="4"
        fill={strokes.dashed.stroke}
      />
    </svg>
  );
}
export default function FactorBoundary() {
  const e = 8,
    m = 12;
  return (
    <DiagramFrame
      meta={diagramMeta("CAP-01")}
      legend={[...comparisonLegend]}
      caption={
        <>
          短い方の線が境界に届けば原因の記述は任意です。見積もりが8分なら、実測が12分を超えると倍率が{" "}
          {limit} 倍を超え、記述が必須になります。
        </>
      }
    >
      <div className="diagram-result">
        見積もり {e} 分・実測 {m} 分<b>{lessonValue("factor", { e, m })} 倍</b>
      </div>
      <Comparison e={e} m={m} />
    </DiagramFrame>
  );
}
