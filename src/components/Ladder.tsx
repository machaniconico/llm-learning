import { useEffect, useState } from "react";
import { advance, db, moduleId } from "../stores/session";
import {
  gradeEstimate,
  type EstimateResult,
} from "../domain/assessment/estimate-grader";
import { scoreQuiz, type QuizScore } from "../domain/assessment/quiz-scorer";
import { createCard } from "../domain/srs/scheduler";
import quiz from "../content/quizzes/m3-attention.json";
import { attentionScoreMatrixBytes } from "../numerics/cost-models";
import {
  applyDelayedTest,
  isPassedState,
  consistentProgress,
} from "../domain/progress/mastery-fsm";
function normalizeFormula(value: FormDataEntryValue | null) {
  return String(value ?? "")
    .normalize("NFKC")
    .trim()
    .replace(/\s+/g, "");
}
export function Derive() {
  const [correct, set] = useState<boolean>();
  return (
    <form
      data-radius="panel"
      className="panel"
      onSubmit={async (e) => {
        e.preventDefault();
        const d = new FormData(e.currentTarget),
          ok =
            normalizeFormula(d.get("variance")) === "d_k" &&
            ["sqrt(d_k)", "√d_k", "√(d_k)"].includes(
              normalizeFormula(d.get("divisor")),
            );
        if (ok) await advance({ deriveCompleted: true });
        set(ok);
      }}
    >
      <h3>導出チェック</h3>
      <p>記号は d_k、平方根は sqrt( ) または √ で表します。</p>
      <label>
        内積の分散
        <input data-testid="derive-blank-1" name="variance" />
      </label>
      <label>
        スコアの除数
        <input data-testid="derive-blank-2" name="divisor" />
      </label>
      <button data-testid="derive-check">答え合わせ</button>
      {correct !== undefined && (
        <p role="status" data-testid="derive-result" data-correct={correct}>
          {correct
            ? "正解です。標準偏差で割ると分散は1です。"
            : "独立な積が何個あるかを考えてください。"}
        </p>
      )}
    </form>
  );
}
const cases = [
  [
    "mask",
    "未来の語を変えると、先頭の出力まで変わった。",
    "三角マスクの向きが逆",
    "出力射影の省略",
    "参照可能なのは列番号が行番号以下の位置です。",
  ],
  [
    "scale",
    "幅を増やすと重みがほぼ一点に集中した。",
    "値行列の列が少ない",
    "スコアの除算が抜けている",
    "内積の分散はキー次元に比例します。",
  ],
] as const;
export function Debug() {
  const [answers, set] = useState<boolean[]>();
  // Native radio inputs work before hydration. Wait for the handler before
  // allowing a submit, which would otherwise navigate away from this lesson.
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault();
        const data = new FormData(e.currentTarget);
        const results = cases.map(([name], i) => data.get(name) === String(i));
        await advance({
          debugCorrectCount: results.filter(Boolean).length,
          debugTotalCount: cases.length,
        });
        set(results);
      }}
    >
      {cases.map(([id, title, a, b, why], i) => (
        <fieldset key={id} data-testid="debug-case" data-case-id={id}>
          <legend>{title}</legend>
          {[a, b].map((choice, j) => (
            <label key={j}>
              <input type="radio" required name={id} value={j} />
              {choice}
            </label>
          ))}
          {answers && (
            <p>
              {answers[i]
                ? "正解 · " + why
                : "もう一度、図 " +
                  (id === "mask" ? "2" : "4") +
                  " と照らし合わせてみましょう。"}
            </p>
          )}
        </fieldset>
      ))}
      <button type="submit" disabled={!ready}>
        {ready ? "原因を確認" : "採点を準備中"}
      </button>
      <p role="status">
        {answers &&
          `診断結果　${answers.filter(Boolean).length} / ${cases.length} 問正解。各問題の解説を確認してください。`}
      </p>
    </form>
  );
}
function Quiz() {
  const [result, set] = useState<QuizScore>();
  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault();
        const data = new FormData(e.currentTarget);
        const answers = quiz.items.map(({ id, correctChoiceId }) => ({
          itemId: id,
          correct: data.get(id) === correctChoiceId,
          confidence:
            data.get("confidence-" + id) === "sure"
              ? ("sure" as const)
              : ("unsure" as const),
        }));
        const r = scoreQuiz(answers),
          now = Date.now();
        await db.transaction(
          "rw",
          ["quizAttempts", "reviewCards", "moduleProgress"],
          async () => {
            await db.table("quizAttempts").add({
              moduleId,
              quizId: quiz.id,
              answers,
              score: r.score,
              attemptedAtMs: now,
            });
            const cards = db.table("reviewCards");
            for (const id of r.srsItemIds) {
              if (!(await cards.get(id)))
                await cards.add({
                  ...createCard(id, now),
                  moduleId,
                  source: "quiz",
                });
            }
            const stored = await db.table("moduleProgress").get(moduleId);
            const progress = stored && consistentProgress(stored);
            if (progress && isPassedState(progress.state)) {
              const delayed = applyDelayedTest(progress, r, now);
              if (["promoted", "kept", "demoted"].includes(delayed.outcome))
                await db.table("moduleProgress").update(moduleId, {
                  state: delayed.record.state,
                  enteredAtMs: delayed.record.enteredAtMs,
                  updatedAtMs: now,
                });
            } else await advance({ quizScore: r.score });
          },
        );
        set(r);
      }}
    >
      <h3>理解度チェック</h3>
      <p>80% で合格。間違えた問題と自信のない問題を翌日の復習に登録します。</p>
      {quiz.items.map(({ id, prompt, choices, explanation }, i) => (
        <fieldset key={id} data-testid="quiz-item" data-item-id={id}>
          <legend>
            {i + 1}. {prompt}
          </legend>
          {choices.map((c) => (
            <label key={c.id}>
              <input required type="radio" name={id} value={c.id} />
              {c.text}
            </label>
          ))}
          <div className="row">
            <label>
              <input
                required
                type="radio"
                name={"confidence-" + id}
                value="sure"
              />
              自信あり
            </label>
            <label>
              <input type="radio" name={"confidence-" + id} value="unsure" />
              迷った
            </label>
          </div>
          {result && <p>{explanation}</p>}
        </fieldset>
      ))}
      <button className="primary" data-testid="quiz-submit">
        採点して復習に登録
      </button>
      {result && (
        <p
          role="status"
          data-testid="quiz-result"
          data-score={result.score}
          data-passed={result.passed}
        >
          {result.correctCount} / {result.total} 正解 ·{" "}
          {result.passed ? "合格" : "もう一度挑戦"} · 復習{" "}
          {result.srsItemIds.length} 問
        </p>
      )}
    </form>
  );
}
export function Assess() {
  const [grade, set] = useState<EstimateResult>(),
    [defense, save] = useState(""),
    [rubric, rate] = useState<string[]>([]);
  return (
    <>
      <form
        data-radius="panel"
        className="panel"
        onSubmit={async (e) => {
          e.preventDefault();
          const d = new FormData(e.currentTarget);
          const expected =
            attentionScoreMatrixBytes({
              batch: 1,
              heads: 32,
              seqLen: 8192,
              bytesPerElement: 2,
            }) /
            2 ** 30;
          const input = String(d.get("answer")).normalize("NFKC").trim();
          const r = gradeEstimate({
            answer: /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(input)
              ? Number(input)
              : NaN,
            unit: String(d.get("unit")),
            assumption: String(d.get("assumption")),
            expected,
            expectedUnit: "GiB",
          });
          if (r.verdict === "correct") await advance({ estimatePassed: true });
          set(r);
        }}
      >
        <h3>スコア行列の容量</h3>
        <p>
          B=1、h=32、n=8192、fp16。1層分の密なスコア行列だけで何 GiB
          必要ですか。
        </p>
        <label>
          見積もり
          <input
            data-testid="estimate-answer"
            name="answer"
            inputMode="decimal"
          />
        </label>
        <label>
          単位
          <input data-testid="estimate-unit" name="unit" />
        </label>
        <label>
          計算の前提
          <textarea data-testid="estimate-assumption" name="assumption" />
        </label>
        <button data-testid="estimate-submit">見積もりを確認</button>
        {grade && (
          <p
            data-testid="estimate-result"
            data-verdict={grade.verdict}
            role="status"
          >
            {
              {
                correct: "正解です。",
                partial: "近いです。1 GiB は 2³⁰ B です。",
                incorrect: "単位と行列の要素数を確認してください。",
                rejected: "前提を書いてください。",
              }[grade.verdict]
            }
            {grade.verdict === "correct" && (
              <span>
                <br />
                8192 行 × 8192 列で 67,108,864 マスです。 32 ヘッド分の表を 1
                マス 2 バイトで保存すると、67,108,864 × 32 × 2 = 4,294,967,296
                バイトです。 1 GiB は 1024 × 1024 × 1024 = 1,073,741,824
                バイトなので、割ると 4 GiB です。
              </span>
            )}
          </p>
        )}
      </form>
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          const text = String(
            new FormData(e.currentTarget).get("defend"),
          ).trim();
          if (text) {
            await db.table("settings").put({ key: "defense-m3", value: text });
            await advance({ defendWritten: true });
            save(text);
            rate([]);
          }
        }}
      >
        <h3>設計を説明する</h3>
        <label>
          生成時に MHA から GQA に変える理由と代償は何ですか。
          <textarea data-testid="defend-input" required name="defend" />
        </label>
        <button data-testid="defend-submit">模範解答と比べる</button>
        {defense && (
          <div
            data-testid="defend-model-diff"
            data-radius="panel"
            className="panel"
          >
            <p>あなたの回答 · {defense}</p>
            <p>
              回答例 · KV
              を32頭から8頭に共有すれば保存量は4分の1になる。表現の自由度が下がるため、長文での精度と生成速度を測って決める。
            </p>
            <h4>自己評価　{rubric.length} / 3</h4>
            <p>自分の回答に含めた項目を選び、残った観点を書き足しましょう。</p>
            {["容量の根拠", "精度への影響", "検証方法"].map((label) => (
              <label key={label}>
                <input
                  type="checkbox"
                  checked={rubric.includes(label)}
                  onChange={(e) =>
                    rate(
                      e.currentTarget.checked
                        ? [...rubric, label]
                        : rubric.filter((key) => key !== label),
                    )
                  }
                />
                {label}を書けた
              </label>
            ))}
          </div>
        )}
      </form>
      <Quiz />
    </>
  );
}
