import LossPreview from "./diagrams/capstone/LossPreview";
import DivergencePreview from "./diagrams/capstone/DivergencePreview";
import { firstPrediction } from "../persistence/predictions";
import { readDecimal } from "./decimal";
import { useState, useEffect } from "react";
import { db } from "../stores/session";
import { submitCapstone } from "../persistence/capstone";
import {
  validateCapstoneReport,
  capstoneDivergence,
  type CapstoneReport,
} from "../domain/assessment/capstone-schema";
import { Defence, response } from "./Defence";
import { Experiment } from "./Experiment";
const prompts = [
  [
    "何を予測するモデルで、なぜその語彙にしましたか。",
    "対象の文章",
    "語彙と長さの関係",
    "日本語の続きを予測する。頻出の文字列をまとめると系列は短くなるが、語彙を倍にすると埋め込み表の容量も倍になる。",
  ],
  [
    "学習曲線からどこで止めるか判断してください。",
    "訓練と検証の区別",
    "停止条件",
    "訓練損失だけが下がり続ける間も、検証損失が3回改善しなければ止める。検証で最良だった重みを使う。",
  ],
  [
    "残差接続の有無をどう比較しましたか。",
    "固定した設定",
    "再現性",
    "同じデータ順と学習率で残差経路だけを外して、未知の文での損失を比較する。種を変えて差のばらつきも測る。",
  ],
  [
    "予算に収めるためどこを変えますか。",
    "削減量の根拠",
    "性能への影響",
    "系列を半分にすると密なスコア表は4分の1。離れた文脈を失うので長文タスクを再評価する。",
  ],
  [
    "改善が偶然でないか確かめる計画を書いてください。",
    "比較する標本",
    "不確かさ",
    "両モデルを同じ未使用問題で評価する。問題の組を保って復元抽出し、正答率差の95%区間がゼロをまたぐか調べる。",
  ],
].map(([q, a, b, m], i) => ({
  id: "defence-" + (i + 1),
  question: q!,
  rubric: [a!, b!],
  model: m!,
}));
export default function CapstoneForm() {
  const [e, estimate] = useState(""),
    [m, measure] = useState(""),
    [ablation, reveal] = useState<CapstoneReport["ablation"]>();
  const [report, set] = useState<CapstoneReport>(),
    [bad, invalid] = useState(false),
    [errors, warn] = useState<string[]>([]),
    [busy, wait] = useState(false);
  useEffect(() => {
    void db
      .table("capstoneSubmissions")
      .orderBy("id")
      .last()
      .then((row) => {
        if (!row) return;
        const saved = validateCapstoneReport(row.report);
        if (saved.ok) set(saved.report);
        else invalid(true);
      })
      .catch(() => invalid(true));
  }, []);
  const [curve, setCurve] = useState("");
  const [eu, setEu] = useState("");
  const [mu, setMu] = useState("");
  const lossCurve = curve
    .normalize("NFKC")
    .trim()
    .replace(/[,、\s]+$/, "")
    .split(/[,、\s]+/)
    .map((n, step) => ({ step, loss: readDecimal(n) }));
  const estimateValue = readDecimal(e),
    measuredValue = readDecimal(m);
  const decision = capstoneDivergence(estimateValue, measuredValue);
  const needed = decision.required;
  const visibleErrors = needed ? errors : errors.filter((id) => id !== "cause");
  const problem = (id: string, text: string) =>
    visibleErrors.includes(id) ? (
      <p role="alert" data-testid={"capstone-error-" + id}>
        {text}
      </p>
    ) : null;
  return (
    <>
      <p
        data-testid="capstone-status"
        role="status"
        data-state={report ? "submitted" : bad ? "invalid-stored" : "none"}
      >
        {report ? "提出済み。前回の回答と例を比較できます。" : "未提出"}
      </p>
      {bad && !report && (
        <p data-testid="capstone-stored-error" role="alert">
          保存済みの報告に不足があります。下のフォームで新しい報告を作成できます。
        </p>
      )}
      {report && (
        <details>
          <summary>提出した実験記録を読む</summary>
          <dl>
            <dt>計測順の損失</dt>
            <dd>{report.lossCurve.map((point) => point.loss).join(" → ")}</dd>
            <dt>予測した理由</dt>
            <dd>{report.ablation.predictionText}</dd>
            <dt>見積もりと実測値</dt>
            <dd>
              {report.estimate.value} {report.estimate.unit} ／{" "}
              {report.measurement.value} {report.measurement.unit}
            </dd>
            <dt>計算の前提</dt>
            <dd>{report.assumption}</dd>
            {report.trimmedCause && (
              <>
                <dt>差が生まれた原因</dt>
                <dd>{report.trimmedCause}</dd>
              </>
            )}
          </dl>
        </details>
      )}
      <Experiment
        id="capstone-ablation"
        label="残差接続だけを外す"
        onReveal={reveal}
      />
      {problem("ablation", "実験の予測を送信してください。")}
      <form
        onSubmit={async (event) => {
          event.preventDefault();
          const data = new FormData(event.currentTarget),
            text = (key: string) => String(data.get(key) ?? "");
          const defence = prompts.map((p) => response(data, p));
          const draft = {
            lossCurve,
            ablation,
            estimate: { value: estimateValue, unit: text("eu") },
            measurement: { value: measuredValue, unit: text("mu") },
            assumption: text("assumption"),
            trimmedCause: text("cause"),
            defence,
          };
          const result = validateCapstoneReport(draft);
          if (!result.ok) {
            const problems = result.errors.map(({ path }) => {
              const [key, i] = path.split(".");
              if (key === "defence") return "defend-" + (Number(i) + 1);
              if (path.endsWith(".unit")) return "unit";
              return key === "trimmedCause"
                ? "cause"
                : key === "lossCurve"
                  ? "loss-curve"
                  : key!;
            });
            // Zod cannot run cross-field refinements when another field is missing.
            if (draft.estimate.unit !== draft.measurement.unit)
              problems.push("unit");
            if (needed && !draft.trimmedCause.trim()) problems.push("cause");
            warn(problems);
            return;
          }
          wait(true);
          try {
            const saved = await db.transaction(
              "rw",
              ["predictionLogs", "capstoneSubmissions"],
              async () => {
                const original = await firstPrediction(db, "capstone-ablation");
                if (
                  !original ||
                  original.predictedAt !== ablation?.predictedAt ||
                  original.revealedAt !== ablation.revealedAt ||
                  original.predictionText !== ablation.predictionText ||
                  original.choice !== ablation.choice
                )
                  return;
                return submitCapstone(
                  db,
                  { ...draft, ablation: original },
                  Date.now(),
                );
              },
            );
            if (!saved) warn(["changed"]);
            else if (saved.ok) {
              set(saved.report);
              warn([]);
            }
          } catch {
            warn(["storage"]);
          } finally {
            wait(false);
          }
        }}
      >
        <h2>実験記録</h2>
        <label>
          損失を計測順に並べます。空白、改行、カンマで区切ってください。
          <textarea
            data-testid="capstone-loss-curve"
            name="curve"
            value={curve}
            onChange={(ev) => setCurve(ev.target.value)}
          />
        </label>
        {problem("loss-curve", "有限の数値を2点以上記入してください。")}
        <LossPreview
          values={lossCurve.map((point) => point.loss)}
          empty={!curve.trim()}
        />
        <h2 id="capstone-measure">見積もりと実測</h2>
        <div className="pair">
          <div>
            <label>
              見積もり
              <input
                data-testid="capstone-estimate"
                value={e}
                onChange={(ev) => estimate(ev.target.value)}
              />
            </label>
            {problem("estimate", "正の数で見積もりを記入してください。")}
            <label>
              見積もりの単位
              <input
                name="eu"
                value={eu}
                onChange={(ev) => setEu(ev.target.value)}
                data-testid="capstone-estimate-unit"
              />
            </label>
          </div>
          <div>
            <label>
              実測値
              <input
                data-testid="capstone-measurement"
                value={m}
                onChange={(ev) => measure(ev.target.value)}
              />
            </label>
            {problem("measurement", "正の数で実測値を記入してください。")}
            <label>
              計測の単位
              <input
                name="mu"
                value={mu}
                onChange={(ev) => setMu(ev.target.value)}
                data-testid="capstone-measurement-unit"
              />
            </label>
          </div>
        </div>
        {problem("unit", "同じ単位を両方に記入してください。")}
        <label>
          計算の前提
          <textarea name="assumption" data-testid="capstone-assumption" />
        </label>
        {problem("assumption", "計算に含めたものを書いてください。")}
        <DivergencePreview
          e={estimateValue}
          m={measuredValue}
          empty={!e.trim() || !m.trim()}
          eu={eu}
          mu={mu}
          decision={decision}
        />
        <label>
          差が生まれた原因（{needed ? "必須" : "任意"}）
          <textarea
            aria-required={needed}
            data-required={needed}
            name="cause"
            data-testid="capstone-cause"
          />
        </label>
        {problem("cause", "1.5倍を超えるため、原因を記述してください。")}
        <h2 id="capstone-design">設計を説明する</h2>
        <p>各問の回答後、すべての観点で自己評価をつけてください。</p>
        {prompts.map((p, i) => (
          <section key={p.id}>
            <h3>問 {i + 1}</h3>
            <Defence
              prompt={p}
              answer={report?.defence.find((r) => r.promptId === p.id)?.answer}
            />
            {problem("defend-" + (i + 1), "説明と各観点の自己評価が必要です。")}
          </section>
        ))}
        <button
          className="primary"
          disabled={busy}
          data-testid="capstone-submit"
        >
          報告を提出する
        </button>
        {problem(
          "changed",
          "保存済みの予測が変更されています。下書きを控えてから再読み込みしてください。",
        )}
        {problem(
          "storage",
          "保存できませんでした。空き容量を確認して再度提出してください。",
        )}
        {!!visibleErrors.length && (
          <p role="alert">入力欄のメッセージを確認してください。</p>
        )}
        {report && (
          <p role="status">提出済みです。各問に回答例を表示しました。</p>
        )}
      </form>
    </>
  );
}
