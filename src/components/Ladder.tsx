import { readDecimal } from "./decimal";
import { useEffect, useRef, useState } from "react";
import { advance, db, type ProgressRow } from "../stores/session";
import {
  gradeEstimate,
  type EstimateResult,
} from "../domain/assessment/estimate-grader";
import { scoreQuiz, type QuizScore } from "../domain/assessment/quiz-scorer";
import { createCard } from "../domain/srs/scheduler";
import { fromSlug } from "../domain/curriculum/course";
import { lessonKey, quizFor } from "./course-content";
import {
  scoreDebugAttempt,
  debugLabState,
} from "../domain/progress/debug-rung";
import { TrainingEvidence, useTrainingEvidence } from "./TrainingEvidence";
import { Experiment } from "./Experiment";
import { updateLab } from "./CourseKit";
import { Defence, response } from "./Defence";
import { Confidence } from "./Diagnostic";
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
export function Derive({ slug = "m3-attention" }: { slug?: string }) {
  const { derive } = lessonKey(slug);
  const m3 = slug === "m3-attention";
  const [correct, set] = useState<boolean>();
  return (
    <form
      data-radius="panel"
      className="panel"
      onSubmit={async (e) => {
        e.preventDefault();
        const d = new FormData(e.currentTarget),
          ok = derive.blanks.every((expected, i) => {
            const input = normalizeFormula(d.get("blank-" + i));
            if (m3)
              return (
                input === expected ||
                (i === 1 && ["√d_k", "√(d_k)"].includes(input))
              );
            return input !== "" && Number(input) === Number(expected);
          });
        if (ok) await advance({ deriveCompleted: true }, fromSlug(slug).id);
        set(ok);
      }}
    >
      <h3>導出チェック</h3>
      {m3 && <p>記号は d_k、平方根は sqrt( ) または √ で表します。</p>}
      {derive.labels.map((label, i) => (
        <label key={label}>
          {label}
          <input data-testid={"derive-blank-" + (i + 1)} name={"blank-" + i} />
        </label>
      ))}
      <button data-testid="derive-check">答え合わせ</button>
      {correct !== undefined && (
        <p role="status" data-testid="derive-result" data-correct={correct}>
          {correct
            ? "正解です。実験で数値を変えてみましょう。"
            : "上の計算例で、何を掛け、何で割るかを確認してください。"}
        </p>
      )}
    </form>
  );
}
interface Answer {
  correct: boolean;
  confidence: "sure" | "unsure";
}
export function Debug({ slug = "m3-attention" }: { slug?: string }) {
  const moduleId = fromSlug(slug).id;
  const { cases } = lessonKey(slug).debug;
  const zoo = moduleId === "M5-TRAIN",
    evaluation = moduleId === "M8-EVAL";
  const evidence = useTrainingEvidence(zoo);
  const [answers, answer] = useState<Record<string, Answer>>({}),
    [follow, record] = useState<Record<string, boolean>>({}),
    [attempt, retry] = useState(0),
    [ready, enable] = useState(false),
    [error, warn] = useState(false);
  // A prediction may finish loading while another case is being answered.
  const latestAnswers = useRef(answers);
  const latestFollow = useRef(follow);
  useEffect(() => enable(true), []);
  const ids = cases.map((c) => c.id);
  function compute(a: typeof answers, f: typeof follow) {
    const results = Object.entries(a).map(([caseId, item]) => ({
      caseId,
      ...item,
      followUpCorrect: f[caseId],
    }));
    const score = scoreDebugAttempt(moduleId, ids, results);
    const pending = zoo ? ids.length - Object.keys(f).length : 0;
    return {
      ...score,
      pending,
      complete: score.passed && pending === 0,
      calibration: scoreQuiz(results.map((r) => ({ ...r, itemId: r.caseId })))
        .calibration,
    };
  }
  const s = compute(answers, follow),
    cal = s.calibration;
  async function save(a: typeof answers, f: typeof follow) {
    const score = compute(a, f);
    if (score.answeredCount !== score.caseCount) return;
    try {
      await db.transaction(
        "rw",
        ["labProgress", "moduleProgress"],
        async () => {
          // Shared follow-ups notify every tab. A delayed notification in a
          // different attempt must not undo a completed diagnosis or its raw score.
          if (zoo) {
            const prior = (
              await db.table<ProgressRow>("moduleProgress").get(moduleId)
            )?.ladder;
            if (
              prior?.debugTotalCount === score.required &&
              prior.debugCorrectCount === score.required
            )
              return;
          }
          await updateLab(
            moduleId === "M3-ATTN" ? "attention-rope" : slug,
            debugLabState(score),
          );
          await advance(
            {
              debugCorrectCount: score.pending ? 0 : score.debugCorrectCount,
              debugTotalCount: score.debugTotalCount,
            },
            moduleId,
          );
        },
      );
      warn(false);
    } catch {
      warn(true);
    }
  }
  return (
    <>
      {moduleId === "M4-GPT" &&
        [
          ["no-residual", "残差接続だけを外す"],
          ["no-layernorm", "層正規化だけを外す"],
          ["post-ln", "正規化を処理後に移す"],
        ].map(([id, label]) => (
          <Experiment key={id} id={"m4-" + id} label={label!} />
        ))}
      <h3>{evaluation ? "判断の練習" : "原因を絞る"}</h3>
      <p>
        {s.caseCount} 問のうち {s.required}{" "}
        問以上で合格です。各問で最初の答えを記録します。
        {zoo &&
          "各症例の確認実験でも予測を記録してください。予測の正誤は得点に含めません。"}
      </p>
      {zoo && (
        <>
          <p>
            実験室の症例番号と対応しています。
            <a href="#stage-lab">曲線を重ねて見る</a>
            か、各問の比較表で変化の起きた時点を探しましょう。曲線の形だけで原因は決まりません。設問の追加情報も使ってください。
          </p>
          {evidence.retry}
        </>
      )}
      {cases.map(({ id, prompt, choices, why, correctOptionId }, i) => (
        <section data-testid="debug-case" data-case-id={id} key={id}>
          {zoo && evidence.series && (
            <TrainingEvidence series={evidence.series} index={i} />
          )}
          <form
            key={attempt}
            onSubmit={async (e) => {
              e.preventDefault();
              if (latestAnswers.current[id]) return;
              const form = new FormData(e.currentTarget);
              const next: typeof answers = {
                ...latestAnswers.current,
                [id]: {
                  correct: form.get("debug-" + id) === correctOptionId,
                  confidence:
                    form.get("debug-confidence-" + id) === "sure"
                      ? "sure"
                      : "unsure",
                },
              };
              latestAnswers.current = next;
              await save(next, latestFollow.current);
              if (latestAnswers.current === next) answer(next);
            }}
          >
            <fieldset disabled={!!answers[id]}>
              <legend>
                {i + 1}. {prompt}
              </legend>
              {choices.map((choice, j) => (
                <label key={choice}>
                  <input
                    type="radio"
                    required
                    name={"debug-" + id}
                    value={String.fromCharCode(97 + j)}
                  />
                  {choice}
                </label>
              ))}
              {evaluation && (
                <Confidence name={"debug-confidence-" + id} required />
              )}
              <button disabled={!ready} data-testid="debug-answer">
                判断を確定
              </button>
            </fieldset>
            {answers[id] && (
              <p
                role="status"
                data-testid="debug-feedback"
                data-correct={answers[id]!.correct}
              >
                {answers[id]!.correct ? "正解です。" : "もう一度考えましょう。"}
                {why}
              </p>
            )}
          </form>
          {zoo && (
            <Experiment
              id={"m5-" + id}
              caseIndex={i}
              label={
                answers[id]
                  ? [
                      "最大の学習率だけを下げる",
                      "更新のたびに勾配を消す",
                      "未来の列を隠す",
                      "一つ先の語を正解に戻す",
                      "行ごとに確率の和を1にする",
                      "入力に位置の情報を足す",
                      "検証用の文を学習から外す",
                      "学習率の助走期間を設ける",
                    ][i]!
                  : "異常な設定を一つだけ修正"
              }
              onReveal={async (_, correct) => {
                const next = { ...latestFollow.current, [id]: correct };
                latestFollow.current = next;
                await save(latestAnswers.current, next);
                if (latestFollow.current === next) record(next);
              }}
            />
          )}
        </section>
      ))}
      {s.answeredCount === s.caseCount && (
        <>
          <div
            role="status"
            data-testid="debug-summary"
            data-correct={s.correctCount}
            data-total={s.caseCount}
            data-required={s.required}
            data-passed={s.passed}
            data-complete={s.complete}
            data-followups-pending={zoo ? s.pending : undefined}
          >
            {s.correctCount} / {s.caseCount} 問正解。
            {s.complete
              ? "合格です。"
              : s.passed
                ? "残りの確認実験は " + s.pending + " 件です。"
                : "解説を確認してから、もう一度試しましょう。"}
            {!s.passed && (
              <button
                data-testid="debug-retry"
                onClick={() => {
                  latestAnswers.current = {};
                  answer(latestAnswers.current);
                  retry(attempt + 1);
                }}
              >
                最初から解き直す
              </button>
            )}
          </div>
          {evaluation && (
            <p
              data-testid="debug-calibration"
              data-sure-correct={cal.sureCorrect}
              data-sure-wrong={cal.sureWrong}
              data-unsure-correct={cal.unsureCorrect}
              data-unsure-wrong={cal.unsureWrong}
            >
              自信あり　正解 {cal.sureCorrect}、不正解 {cal.sureWrong}
              。迷った　正解 {cal.unsureCorrect}、不正解 {cal.unsureWrong}。
            </p>
          )}
        </>
      )}
      {error && (
        <p role="alert">
          保存できませんでした。
          <button onClick={() => save(answers, follow)}>再保存</button>
        </p>
      )}
    </>
  );
}
function Quiz({ slug }: { slug: string }) {
  const quiz = quizFor(slug),
    moduleId = fromSlug(slug).id;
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
            } else await advance({ quizScore: r.score }, moduleId);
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
export function Assess({ slug = "m3-attention" }: { slug?: string }) {
  const { estimate, defend } = lessonKey(slug),
    moduleId = fromSlug(slug).id;
  const [grades, set] = useState<Record<string, EstimateResult>>({}),
    [defense, save] = useState(""),
    [error, warn] = useState(false);
  return (
    <>
      {estimate.drills.map(({ id, prompt, unit, why, expected }) => {
        const grade = grades[id];
        return (
          <form
            key={id}
            className="panel"
            data-radius="panel"
            data-testid="estimate-drill"
            data-drill-id={id}
            onSubmit={async (e) => {
              e.preventDefault();
              const form = new FormData(e.currentTarget);
              const result = gradeEstimate({
                answer: readDecimal(form.get("answer")),
                assumption: String(form.get("assumption")),
                unit: String(form.get("unit")),
                expectedUnit: unit,
                expected:
                  moduleId === "M3-ATTN"
                    ? attentionScoreMatrixBytes({
                        batch: 1,
                        heads: 32,
                        seqLen: 8192,
                        bytesPerElement: 2,
                      }) /
                      2 ** 30
                    : expected,
              });
              const next = { ...grades, [id]: result };
              const estimatePassed = estimate.drills.every(
                (d) => next[d.id]?.verdict === "correct",
              );
              await advance({ estimatePassed }, moduleId);
              set(next);
            }}
          >
            <h3>{moduleId === "M3-ATTN" ? "スコア行列の容量" : "見積もり"}</h3>
            <p>{prompt}</p>
            <label>
              見積もり
              <input
                data-testid="estimate-answer"
                name="answer"
                inputMode="decimal"
              />
            </label>
            <label>
              単位（{unit}）<input data-testid="estimate-unit" name="unit" />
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
                    partial: "近いです。",
                    incorrect: "もう一度、桁と単位を確認しましょう。",
                    rejected: "前提を書いてください。",
                  }[grade.verdict]
                }
                {grade.verdict !== "rejected" && why}
              </p>
            )}
          </form>
        );
      })}
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          const submission = response(new FormData(e.currentTarget), defend);
          warn(!submission.answer);
          if (!submission.answer) return;
          await db.transaction(
            "rw",
            ["settings", "moduleProgress"],
            async () => {
              await db.table("settings").put({
                key: "defense-" + slug.slice(0, 2),
                value: submission.answer,
              });
              await db.table("settings").put({
                key: "rubric-" + slug,
                value: JSON.stringify(submission.ratings),
              });
              await advance({ defendWritten: true }, moduleId);
            },
          );
          save(submission.answer);
        }}
      >
        <h3>設計を説明する</h3>
        <p>回答後に自己評価をつけられます。評価は任意です。</p>
        <Defence prompt={defend} standalone answer={defense} />
        {error && <p role="alert">空白以外の文字を入力してください。</p>}
      </form>
      <Quiz slug={slug} />
    </>
  );
}
