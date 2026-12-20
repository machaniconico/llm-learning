import { useEffect, useRef, useState } from "react";
import { liveQuery } from "dexie";
import {
  directions,
  firstPrediction,
  recordPrediction,
} from "../persistence/predictions";
import { createPredictionGate } from "../domain/assessment/prediction-gate";
import type { CapstoneReport } from "../domain/assessment/capstone-schema";
import { db } from "../stores/session";
import { loadFixture } from "./CourseKit";
type Observation = { id: string; heldOutLoss: number };
type Ablation = CapstoneReport["ablation"];
async function comparison(id: string, caseIndex?: number) {
  if (caseIndex !== undefined) {
    const { bugZoo } = await loadFixture<{
      bugZoo: { baseline: Observation; cases: { record: Observation }[] };
    }>("m5-training-bugzoo");
    return [
      bugZoo.cases[caseIndex]!.record.heldOutLoss,
      bugZoo.baseline.heldOutLoss,
    ] as const;
  }
  const { ablations } = await loadFixture<{ ablations: Observation[] }>(
    "m4-transformer-gpt",
  );
  return [
    ablations.find((x) => x.id === "baseline")!.heldOutLoss,
    ablations.find(
      (x) =>
        x.id === (id === "capstone-ablation" ? "no-residual" : id.slice(3)),
    )!.heldOutLoss,
  ] as const;
}

export function Experiment({
  id,
  label,
  caseIndex,
  onReveal,
}: {
  id: string;
  label: string;
  caseIndex?: number;
  onReveal?: (log: Ablation, correct: boolean) => void;
}) {
  const [ready, enable] = useState(false),
    [attempt, retry] = useState(0),
    [saved, remember] = useState<Ablation>(),
    [reason, edit] = useState(""),
    [choice, choose] = useState(""),
    [busy, wait] = useState(false),
    [error, warn] = useState(""),
    [result, show] = useState<{
      log: Ablation;
      a: number;
      b: number;
      direction: string;
    }>();
  const follow = caseIndex !== undefined;
  const settings = follow
    ? ["症例 " + (caseIndex + 1) + " のまま", label]
    : ["残差接続あり・正規化は処理前", label];
  const step = result ? 3 : saved || busy || (choice && reason.trim()) ? 2 : 1;
  const locked = !ready || busy || !!saved;
  const cached = useRef<readonly [number, number] | undefined>(undefined);
  const notify = useRef(onReveal);
  useEffect(() => {
    notify.current = onReveal;
  }, [onReveal]);
  useEffect(() => {
    // Listen before enabling the form, so data from another tab wins even
    // while this tab is editing, fetching the fixture or returning from sleep.
    const changes = liveQuery(() => firstPrediction(db, id)).subscribe(
      (first) => {
        if (first) remember((previous) => previous ?? first);
        enable(true);
      },
      () => {
        enable(false);
        warn("予測の記録を確認できませんでした。保存設定を確認してください。");
      },
    );
    return () => changes.unsubscribe();
  }, [id, attempt]);
  useEffect(() => {
    if (!saved) return;
    let active = true;
    async function restore(log: Ablation) {
      try {
        const [a, b] = cached.current ?? (await comparison(id, caseIndex));
        if (!active) return;
        if (!Number.isFinite(a) || !Number.isFinite(b)) throw Error();
        const direction = a > b ? "a-greater" : b > a ? "b-greater" : "equal";
        warn("");
        show({ a, b, log, direction });
        notify.current?.(log, direction === log.choice);
      } catch {
        if (active)
          warn(
            "予測は記録済みです。接続を確認して結果を再読み込みしてください。",
          );
      }
    }
    void restore(saved);
    return () => {
      active = false;
    };
  }, [id, caseIndex, saved, attempt]);
  return (
    <form
      className="panel"
      data-radius="panel"
      data-testid="prediction-gate"
      data-experiment-id={id}
      onSubmit={async (e) => {
        e.preventDefault();
        if (locked) return;
        const text = reason.trim();
        if (!text) {
          warn("理由を一つ書いてください。");
          return;
        }
        wait(true);
        warn("");
        try {
          const predictedAt = Date.now();
          let values: readonly [number, number] | undefined;
          const gate = createPredictionGate<readonly [number, number]>({
            resolveResult: () => values,
            nowMs: Date.now,
          });
          if (!gate.submitPrediction(id, text, choice, predictedAt).ok)
            throw Error();
          values = await comparison(id, caseIndex);
          if (!values.every(Number.isFinite)) throw Error();
          const { revealedAt } = gate.getExperimentResult(id)!;
          cached.current = values;
          const log = {
            experimentId: id,
            choice,
            predictionText: text,
            predictedAt,
            revealedAt,
          };
          const first = await recordPrediction(db, log);
          remember((previous) => previous ?? first);
        } catch {
          warn(
            "実験データの取得か保存に失敗しました。接続と保存設定を確認し、再度予測を送ってください。",
          );
        } finally {
          wait(false);
        }
      }}
    >
      {follow ? <h4>確定用最小実験</h4> : <h3>条件を変える実験</h3>}
      <ol className="prediction-steps" aria-label="実験の手順">
        {["結果を予測", "実験を実行して検証", "予測との差分を確認"].map(
          (title, i) => (
            <li key={title} aria-current={step === i + 1 ? "step" : undefined}>
              Step {i + 1}: {title}
            </li>
          ),
        )}
      </ol>
      <p>
        小型モデルを同じ乱数で学習させます。未知の文章で測る損失はどちらが大きいでしょう。小さい方が予測は良好です。
      </p>
      {settings.map((name, i) => (
        <p
          key={name}
          data-testid={"prediction-setting-" + (i ? "b" : "a")}
          data-setting={JSON.stringify({ condition: name })}
        >
          {i ? "B" : "A"} {name}
        </p>
      ))}
      <label>
        予測の理由
        <textarea
          disabled={locked}
          required
          value={saved?.predictionText ?? reason}
          onChange={(event) => edit(event.currentTarget.value)}
          name="reason"
          data-testid="prediction-text"
        />
      </label>
      <div className="row">
        {directions.map((key, i) => (
          <label key={key}>
            <input
              required
              type="radio"
              disabled={locked}
              data-testid={"prediction-choice-" + key}
              checked={(saved?.choice ?? choice) === key}
              onChange={() => choose(key)}
              name="direction"
              value={key}
            />
            {["A が大きい", "B が大きい", "同じ"][i]}
          </label>
        ))}
      </div>
      <button disabled={locked} data-testid="prediction-submit">
        {saved
          ? "記録済み"
          : !ready
            ? "記録を確認中"
            : busy
              ? "計算中"
              : "予測して結果を見る"}
      </button>
      {error && (
        <p role="alert">
          {error}
          {(!ready || saved) && (
            <button
              type="button"
              onClick={() => {
                warn("");
                retry((n) => n + 1);
              }}
            >
              再読み込み
            </button>
          )}
        </p>
      )}
      {result && (
        <div
          role="status"
          data-testid="experiment-result"
          data-setting-a-value={result.a}
          data-setting-b-value={result.b}
          data-direction={result.direction}
          data-predicted-at={result.log.predictedAt}
          data-revealed-at={result.log.revealedAt}
        >
          <p>
            同じ未使用テスト文での損失 A {result.a.toPrecision(6)} B{" "}
            {result.b.toPrecision(6)}
          </p>
          <p
            data-testid={follow ? "followup-feedback" : undefined}
            data-correct={result.log.choice === result.direction}
          >
            {result.log.choice === result.direction
              ? "予測と一致しました。"
              : "予測と異なりました。"}
            この条件での結果です。別の乱数でも差が残るか確かめましょう。
          </p>
        </div>
      )}
    </form>
  );
}
