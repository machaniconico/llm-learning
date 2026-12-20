import { diagramMeta } from "../../../content/diagrams/catalog";
import {
  CAPSTONE_DIVERGENCE_LIMIT as limit,
  type capstoneDivergence,
} from "../../../domain/assessment/capstone-schema";
import { DiagramFrame } from "../DiagramFrame";
import { Comparison, comparisonLegend } from "./FactorBoundary";

export default function DivergencePreview({
  e,
  m,
  empty,
  eu,
  mu,
  decision,
}: {
  e: number;
  m: number;
  empty: boolean;
  eu: string;
  mu: string;
  decision: ReturnType<typeof capstoneDivergence>;
}) {
  const { required, ratio } = decision;
  const message = empty
    ? "見積もりと実測値を入力してください。"
    : ratio === null
      ? "どちらも 0 より大きい有限の数にしてください。"
      : !eu.trim() || !mu.trim()
        ? "両方の単位を入力してください。"
        : eu !== mu
          ? "単位が異なります。同じ単位に換算してください。"
          : null;
  return (
    <DiagramFrame
      meta={diagramMeta("CAP-03")}
      legend={message ? [] : [...comparisonLegend]}
      plotted={message ? undefined : [e, m]}
      caption="短い方の線が境界より左で止まると原因の記述が必要です。境界付近では線が重なって見えるため、表示された判定を確認してください。"
    >
      <div className="diagram-result" role="status">
        {message ?? (
          <>
            <b data-testid="capstone-ratio" data-value={ratio}>
              {ratio} 倍
            </b>
            <strong>
              {limit}倍
              {required ? "超・原因の記述は必須" : "以下・原因の記述は任意"}
            </strong>
          </>
        )}
      </div>
      {!message && <Comparison e={e} m={m} />}
    </DiagramFrame>
  );
}
