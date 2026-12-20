import { diagramMeta } from "../../../content/diagrams/catalog";
import { DiagramFrame } from "../DiagramFrame";
import { SeriesPlot } from "../primitives/SeriesPlot";
export default function LossPreview({
  values,
  empty,
}: {
  values: number[];
  empty: boolean;
}) {
  const invalid = values.findIndex((v) => !Number.isFinite(v));
  const message = empty
    ? "計測した損失を入力してください。"
    : invalid >= 0
      ? invalid + 1 + " 点目を有限の数に直してください。"
      : values.length < 2
        ? "もう1点入力すると折れ線が表示されます。"
        : null;
  return (
    <DiagramFrame
      meta={diagramMeta("CAP-02")}
      plotted={message ? undefined : values}
      legend={[{ style: "solid", label: "損失" }]}
      caption="横軸は左から計測順、縦軸は損失です。等間隔の記録を使い、どこで改善が緩やかになるかを確認します。"
    >
      <div className="diagram-result" role="status">
        {message ?? (
          <>
            {values.length} 点
            <b>
              {values[0]} → {values.at(-1)}
            </b>
          </>
        )}
      </div>
      {!message && <SeriesPlot values={values} line />}
    </DiagramFrame>
  );
}
