import { useMemo, useState, useEffect } from "react";
import { useMission } from "../components/CourseKit";
import { formatBytesIEC } from "../numerics/cost-models";
import { kvSimulation } from "../numerics/sampling";
import { sampleSettings } from "../runtime/lab-protocol";
import { format, brief, useFields } from "./advanced/Fields";
import { useSimulation } from "./advanced/useSimulation";

const options = {
  temperature: { label: "温度", initial: 1, min: 0, integer: false },
  "top-k": { label: "上位の数（top-k）", initial: 0, min: 0 },
  "top-p": {
    label: "累積確率（top-p）",
    initial: 1,
    min: 0,
    positive: true,
    integer: false,
    max: 1,
  },
};
const dimensions = {
  tokens: { label: "系列長 T", initial: 4096, max: 1_048_576 },
  layers: { label: "層数 L", initial: 32, max: 4096 },
  "d-model": { label: "表現の幅 d", initial: 4096, max: 262144 },
};
function Distribution({ finish }: { finish: () => void }) {
  const [text, edit] = useState("2, 1, 0.5, 0, -1, -2.5");
  const { fields, values } = useFields("sampling", options);
  const { temperature, "top-k": k, "top-p": p } = values;
  const logits = useMemo(
    () => text.split(",").map((v) => (v.trim() === "" ? NaN : Number(v))),
    [text],
  );
  const job = useMemo(() => {
    const input = sampleSettings.safeParse({ logits, temperature, k, p });
    return input.success
      ? { type: "sample" as const, input: input.data }
      : null;
  }, [logits, temperature, k, p]);
  const { outcome, retry } = useSimulation(job);
  const probs =
    outcome?.result?.type === "sample" ? outcome.result.values : null;
  const badLogits = logits.length > 128 || !logits.every(Number.isFinite);
  return (
    <>
      <h3>次の候補を絞り込む</h3>
      <p>
        温度を下げると上位に確率が集まります。top-k は 0 で制限を外し、top-p
        は累積確率が指定値に届いたところで打ち切ります。
      </p>
      <label>
        候補ごとの得点（カンマ区切り）
        <input
          data-testid="sampling-logits"
          value={text}
          maxLength={2048}
          aria-invalid={badLogits}
          aria-describedby={badLogits ? "logits-error" : undefined}
          onChange={(e) => edit(e.target.value)}
        />
      </label>
      {badLogits && (
        <p id="logits-error" role="alert">
          数値を1個から128個まで、半角のカンマで区切ってください。
        </p>
      )}
      {fields}
      {job &&
        (!probs ? (
          outcome?.error ? (
            <div role="alert">
              {outcome.error} <button onClick={retry}>再試行</button>
            </div>
          ) : (
            <p
              role="status"
              style={{ minHeight: Math.min(640, 112 + logits.length * 41) }}
            >
              分布を計算しています。
            </p>
          )
        ) : (
          <ProbabilityTable
            probabilities={probs}
            logits={logits}
            changed={temperature !== 1}
            finish={finish}
          />
        ))}
    </>
  );
}
function ProbabilityTable({
  probabilities,
  logits,
  changed,
  finish,
}: {
  probabilities: number[];
  logits: number[];
  changed: boolean;
  finish: () => void;
}) {
  useEffect(() => {
    if (changed) finish();
  }, [changed, probabilities]);
  return (
    <figure
      className="series"
      data-testid="live-diagram"
      data-diagram-id="candidate-distribution"
      data-source="numerics"
      data-plotted={JSON.stringify(probabilities)}
      aria-label="絞り込み後の候補ごとの確率"
    >
      <table>
        <thead>
          <tr>
            <th>番号</th>
            <th>得点</th>
            <th>比率</th>
            <th>確率</th>
          </tr>
        </thead>
        <tbody>
          {probabilities.map((value, i) => (
            <tr
              key={i}
              data-testid="sampling-prob"
              data-index={i}
              data-prob={value}
            >
              <th scope="row">{i}</th>
              <td>{brief(logits[i]!)}</td>
              <td className="probability">
                <svg viewBox="0 0 150 12" aria-hidden="true">
                  <rect
                    width={150 * value}
                    height={12}
                    fill="var(--color-accent)"
                  />
                </svg>
              </td>
              <td>{brief(value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption>
        棒が横幅いっぱいのとき確率は 1 です。
        {changed && "温度の変更を反映しました。"}
      </figcaption>
    </figure>
  );
}
export default function SamplingKvLab({ slug }: { slug: string }) {
  const { mission, complete } = useMission(slug, [
    "温度を1から変える",
    "「1語進める」を3回押す",
    "系列長を4096から変える",
  ]);
  const [step, move] = useState(0);
  const [advances, record] = useState(0);
  const kv = useFields("kv", dimensions, (key, value) => {
    if (key === "tokens") {
      move(0);
      if (value !== 4096) complete(2);
    }
  });
  const { tokens, layers, "d-model": width } = kv.values;
  const cost = kv.valid ? kvSimulation(step, tokens, layers, width) : null;
  return (
    <div className="lab workbook" data-testid="sampling-lab">
      {mission}
      <Distribution finish={() => complete(0)} />
      <h3>過去のキーと値を再利用する</h3>
      <p>
        各位置のキーと値を fp16
        で保存します。系列長を変えると生成位置は先頭に戻ります。
      </p>
      {kv.fields}
      {cost && (
        <>
          <p className="reading">
            1系列分の KV キャッシュ　
            <strong data-testid="kv-memory" data-bytes={cost.bytes}>
              {formatBytesIEC(cost.bytes)}
            </strong>
            <br />
            {format(cost.bytes)} バイト
          </p>
          <div className="row">
            <button
              data-testid="kv-step"
              className="primary"
              disabled={step >= tokens}
              onClick={() => {
                move(step + 1);
                if (advances < 3) record(advances + 1);
                if (advances === 2) complete(1);
              }}
            >
              1語進める
            </button>
            <button data-testid="kv-run" onClick={() => move(tokens)}>
              最後まで計算
            </button>
            <button data-testid="kv-reset" onClick={() => move(0)}>
              先頭に戻る
            </button>
          </div>
          <div aria-live="polite">
            <p>
              生成した語数　
              <strong data-testid="kv-step-index" data-value={step}>
                {format(step)}
              </strong>{" "}
              / {format(tokens)}
            </p>
            <table>
              <caption>キーと値を計算した位置の延べ数</caption>
              <tbody>
                <tr>
                  <th scope="row">毎回計算</th>
                  <td
                    data-testid="kv-count-nocache"
                    data-value={cost.withoutCache}
                  >
                    {format(cost.withoutCache)}
                  </td>
                </tr>
                <tr>
                  <th scope="row">再利用</th>
                  <td data-testid="kv-count-cache" data-value={cost.withCache}>
                    {format(cost.withCache)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
