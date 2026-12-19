import { useState, useEffect } from "react";
import { z } from "zod";
import { useMission, LiveDiagram } from "../components/CourseKit";
import {
  compareModels,
  studyError,
  powerEstimate,
} from "../numerics/lab-statistics";
import { bootstrapSettings, type Job } from "../runtime/lab-protocol";
import { Fixture } from "./advanced/Fixture";
import { useFields, format, brief } from "./advanced/Fields";
import { useSimulation } from "./advanced/useSimulation";

const results = z.array(z.union([z.literal(0), z.literal(1)])).min(1);
const schema = z.object({
  bootstrap: bootstrapSettings.extend({ coverage: z.number().min(0).max(1) }),
  paired: z
    .object({
      a: results,
      b: results,
      accuracyA: z.number(),
      accuracyB: z.number(),
    })
    .refine(
      ({ a, b }) => a.length === b.length && a.some((x, i) => x !== b[i]),
    ),
});
type Data = z.infer<typeof schema>;
const stats = {
  n: { label: "問題数 n", initial: 500, max: 1_000_000_000_000 },
  p: { label: "正答率 p", initial: 0.8, min: 0, max: 1, integer: false },
};
const probability = { integer: false, min: 0.000001, max: 0.999999 };
const power = {
  p: { label: "基準の正答率", initial: 0.8, ...probability },
  diff: { label: "見つけたい差", initial: 0.02, ...probability },
  alpha: { label: "有意水準（両側）", initial: 0.05, ...probability },
  power: { label: "検出力", initial: 0.8, ...probability },
};

function Bootstrap({
  config,
  finish,
}: {
  config: Data["bootstrap"];
  finish: () => void;
}) {
  const [job, start] = useState<Job | null>(null);
  const { outcome } = useSimulation(job);
  const result = outcome?.result;
  const done = result?.type === "bootstrap",
    running = !!job && !outcome;
  useEffect(() => {
    if (done) finish();
  }, [done]);
  return (
    <>
      <h3>95%信頼区間を繰り返し作る</h3>
      <p>
        固定した実験条件で、真の正答率 {config.trueP} から {config.n}{" "}
        問分の正誤を生成します。これを復元抽出で {config.resamples}{" "}
        回取り直し、正答率の中央95%を区間とします。
      </p>
      <p>
        乱数の種 {config.seed}　実験{" "}
        <strong
          data-testid="bootstrap-simulations"
          data-value={config.simulations}
        >
          {format(config.simulations)}
        </strong>{" "}
        回
      </p>
      <button
        className="primary"
        data-testid="bootstrap-run"
        disabled={running}
        onClick={() => start({ type: "bootstrap", input: config })}
      >
        {running
          ? "抽出中"
          : outcome?.error
            ? "再試行"
            : done
              ? "同じ条件で再実行"
              : "再標本化を実行"}
      </button>
      <div
        role="status"
        data-testid="bootstrap-status"
        data-state={running ? "running" : done ? "done" : "idle"}
      >
        {running && <p>真の正答率を含む区間を数えています。</p>}
        {outcome?.error && <p>{outcome.error}</p>}
        {done && (
          <div className="reading">
            <strong>被覆率</strong>
            <p>
              ブラウザーでの実測　
              <span data-value={result.coverage}>
                {result.coverage.toFixed(4)}
              </span>
              <br />
              NumPy の参照実験　
              <span
                data-testid="bootstrap-coverage"
                data-value={config.coverage}
              >
                {config.coverage.toFixed(4)}
              </span>
            </p>
            同じ乱数の種でも、生成方式が異なると標本が変わります。どちらの被覆率も、区間が真の値を含んだ割合です。
          </div>
        )}
      </div>
    </>
  );
}
function Compare({
  data,
  finish,
}: {
  data: Data["paired"];
  finish: () => void;
}) {
  const [comparison, set] = useState<ReturnType<typeof compareModels>>();
  return (
    <>
      <h3>同じ設問で二つのモデルを比べる</h3>
      <p>
        共通の {data.a.length} 問に対し、正答率は A が {data.accuracyA}、B が{" "}
        {data.accuracyB} です。両側5%で差を検定します。
      </p>
      <button
        data-testid="compare-run"
        onClick={() => {
          set(compareModels(data.a, data.b));
          finish();
        }}
      >
        対応の有無で比べる
      </button>
      {comparison && (
        <div role="status">
          <p
            data-testid="unpaired-result"
            data-significant={comparison.pooled.pValue < 0.05}
            data-statistic={comparison.pooled.z}
          >
            対応なし（2標本比率検定）　z = {brief(comparison.pooled.z)}、p ={" "}
            {brief(comparison.pooled.pValue)}。
            <strong>
              {comparison.pooled.pValue < 0.05 ? "有意差あり" : "有意差なし"}
            </strong>
          </p>
          <p
            data-testid="paired-result"
            data-significant={comparison.matched.pValue < 0.05}
            data-statistic={comparison.matched.statistic}
          >
            対応あり（マクネマー検定）　χ² ={" "}
            {brief(comparison.matched.statistic)}、p ={" "}
            {brief(comparison.matched.pValue)}。
            <strong>
              {comparison.matched.pValue < 0.05 ? "有意差あり" : "有意差なし"}
            </strong>
          </p>
          <p>
            同じ設問への回答を対応させると、A だけ正解の{" "}
            {comparison.matched.n10} 問と B だけ正解の {comparison.matched.n01}{" "}
            問に絞って差を調べられます。
          </p>
        </div>
      )}
    </>
  );
}
export default function EvalStatsLab({ slug }: { slug: string }) {
  const { mission, complete } = useMission(slug, [
    "問題数を500から変える",
    "再標本化を実行して被覆率を確かめる",
    "同じ設問の結果を二通りの検定で比べる",
  ]);
  const se = useFields("stats", stats, (k, v) => {
    if (k === "n" && v !== 500) complete(0);
  });
  const plan = useFields("power", power);
  const plot = se.valid ? studyError(se.values.n, se.values.p) : null;
  const needed = plan.valid ? powerEstimate(plan.values) : null;
  return (
    <div className="lab workbook" data-testid="evalstats-lab">
      {mission}
      <h3>正答率のばらつき</h3>
      {se.fields}
      {plot && (
        <>
          <p className="reading" aria-live="polite">
            標準誤差　
            <strong data-testid="stats-se" data-value={plot.errors[0]}>
              {plot.errors[0]!.toFixed(4)}
            </strong>
          </p>
          <LiveDiagram
            id="sample-size-error"
            values={plot.errors}
            caption={
              "標準誤差を、左から " +
              plot.counts.map(format).join("、") +
              " 問の順に比べます。"
            }
          />
        </>
      )}
      <h3>差を検出するのに必要な問題数</h3>
      <p>
        独立した同じ大きさの二群を比べます。2ポイントの差は 0.02
        と入力してください。
      </p>
      {plan.fields}
      {plan.valid &&
        (needed ? (
          <p className="reading" aria-live="polite">
            各群{" "}
            <strong data-testid="power-n-per-group" data-value={needed}>
              {format(needed)}
            </strong>{" "}
            問
          </p>
        ) : (
          <p role="alert">
            検出力は有意水準より大きくし、見つけたい差を確認してください。
          </p>
        ))}
      <Fixture slug={slug} schema={schema}>
        {(data) => (
          <>
            <Bootstrap config={data.bootstrap} finish={() => complete(1)} />
            <Compare data={data.paired} finish={() => complete(2)} />
          </>
        )}
      </Fixture>
    </div>
  );
}
