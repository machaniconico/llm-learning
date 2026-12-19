import { useState } from "react";
import { useMission } from "../components/CourseKit";
import { GPT2_SMALL } from "../numerics/gpt";
import { inspectGpt } from "../numerics/lab-gpt";
import { useFields, format } from "./advanced/Fields";

const fields = {
  B: { label: "バッチ数 B", initial: 1 },
  T: { label: "系列長 T", initial: GPT2_SMALL.contextLength },
  d: { label: "表現の幅 d", initial: GPT2_SMALL.dModel },
  h: { label: "ヘッド数 h", initial: GPT2_SMALL.numHeads },
  L: { label: "層数 L", initial: GPT2_SMALL.numLayers },
  V: { label: "語彙数 V", initial: GPT2_SMALL.vocabSize },
};
export default function ShapeAndParamLab({ slug }: { slug: string }) {
  const { mission, complete } = useMission(slug, [
    "層数 L を12から変える",
    "単語埋め込みと出力層の重み共有を切り替える",
    "系列長 T を1024から変える",
  ]);
  const [tied, tie] = useState(true);
  const gpt = useFields("gpt", fields, (key, value) => {
    if (key === "L" && value !== fields.L.initial) complete(0);
    if (key === "T" && value !== fields.T.initial) complete(2);
  });
  let result: ReturnType<typeof inspectGpt> | undefined;
  let error = "各欄に正の整数を入力してください。";
  if (gpt.valid) {
    try {
      result = inspectGpt(gpt.values, tied);
    } catch (e) {
      if (e instanceof RangeError) error = e.message;
      else throw e;
    }
  }
  return (
    <div className="lab workbook" data-testid="gpt-lab">
      {mission}
      <h3>GPT-2 small から設計を変える</h3>
      <p>
        系列長と位置埋め込みの長さを同じ T に設定します。中間層の幅は
        4d、線形層にはバイアスを使います。
      </p>
      {gpt.fields}
      <button
        data-testid="gpt-tie-toggle"
        role="switch"
        aria-checked={tied}
        aria-label="重みの共有（単語埋め込みと出力層）"
        onClick={() => {
          tie(!tied);
          complete(1);
        }}
      >
        重みの共有　{tied ? "オン" : "オフ"}
      </button>
      {!result ? (
        <p data-testid="gpt-error" role="alert">
          {error}
        </p>
      ) : (
        <>
          <p className="reading" aria-live="polite">
            学習するパラメータ　
            <strong data-testid="param-total" data-params={result.total}>
              {format(result.total)}
            </strong>{" "}
            個
          </p>
          <figure
            className="series"
            data-testid="live-diagram"
            data-diagram-id="gpt-counts"
            data-source="numerics"
            data-plotted={JSON.stringify(result.totals)}
            aria-label="構成要素ごとのパラメータ数"
          >
            <svg
              viewBox={"0 0 360 " + result.rows.length * 28}
              aria-hidden="true"
            >
              {result.rows.map((r, i) => (
                <g key={r.name} transform={"translate(0 " + i * 28 + ")"}>
                  <text x={1} y={19} fontSize={14}>
                    {r.label}
                  </text>
                  <rect
                    x={112}
                    y={5}
                    width={(240 * result!.totals[i]!) / result!.total}
                    height={16}
                    fill="var(--color-accent)"
                  />
                </g>
              ))}
            </svg>
            <figcaption>
              棒の長さは全体に占める割合です。ブロックは全層を合計しています。
            </figcaption>
          </figure>
          <table>
            <caption>重みの内訳</caption>
            <thead>
              <tr>
                <th>場所</th>
                <th>繰り返し</th>
                <th>一つの個数</th>
              </tr>
            </thead>
            <tbody>
              {result.rows.map((r) => (
                <tr
                  key={r.name}
                  data-testid="param-row"
                  data-name={r.name}
                  data-params={r.params}
                  data-multiplier={r.multiplier}
                >
                  <th scope="row">{r.name}</th>
                  <td>× {r.multiplier}</td>
                  <td>{format(r.params)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <table>
            <caption>
              入力から出力への形状変化（同じ形のブロックは一層分）
            </caption>
            <thead>
              <tr>
                <th>テンソル</th>
                <th>各軸の長さ</th>
              </tr>
            </thead>
            <tbody>
              {result.shapes.map((row) => (
                <tr
                  key={row.name}
                  data-testid="shape-row"
                  data-name={row.name}
                  data-shape={row.shape.join(",")}
                >
                  <th scope="row">{row.name}</th>
                  <td>{row.shape.join(" × ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
}
