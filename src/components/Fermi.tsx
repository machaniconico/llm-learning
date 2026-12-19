import { readDecimal } from "./decimal";
import { useEffect, useState, useRef } from "react";
import { templates } from "../content/estimates/fermi-templates.json";
import { db } from "../stores/session";
import { scoreQuiz, type QuizAnswer } from "../domain/assessment/quiz-scorer";
import {
  gradeEstimate,
  type EstimateVerdict,
} from "../domain/assessment/estimate-grader";
import { Confidence } from "./Diagnostic";
import { LiveDiagram } from "./CourseKit";
type Mode = "idle" | "running" | "finished" | "locked";
const messages = {
  rejected: "入力を確認してください。",
  correct: "正解です。",
  partial: "近いです。",
  incorrect: "桁や単位を見直しましょう。",
};
function Calibration({ answers }: { answers: QuizAnswer[] }) {
  const points = ["unsure", "sure"]
    .map((key) => {
      const rows = answers.filter((r) => r.confidence === key);
      return {
        label: key === "sure" ? "自信あり" : "迷った",
        ...scoreQuiz(rows),
      };
    })
    .filter((r) => r.total);
  return (
    <section
      data-testid="calibration-curve"
      data-answered={answers.length}
      data-points={points.length}
    >
      <h4>直近の正答率と自信</h4>
      {points.length ? (
        <LiveDiagram
          id="confidence"
          values={points.map((p) => p.score)}
          caption={
            points
              .map(
                (p) =>
                  p.label + " " + p.correctCount + " / " + p.total + " 問正解",
              )
              .join("、") + "。縦軸は正解の割合です。"
          }
        />
      ) : (
        <p>時間内の回答がありませんでした。</p>
      )}
    </section>
  );
}
export default function Fermi() {
  const [mode, set] = useState<Mode>("idle"),
    [remaining, tick] = useState(0),
    [answers, record] = useState<QuizAnswer[]>([]),
    [saved, show] = useState<QuizAnswer[]>(),
    [feedback, tell] = useState<{ verdict: EstimateVerdict; text: string }>(),
    [failed, warn] = useState(false),
    [offset, rotate] = useState(0);
  const deadline = useRef(0),
    busy = useRef(false);
  const question = templates[(offset + answers.length) % templates.length]!;
  const running = mode === "running";
  useEffect(() => {
    void db
      .table("quizAttempts")
      .reverse()
      .filter(
        (row) => row.quizId === "fermi-timed" && row.moduleId === "M7-SCALE",
      )
      .first()
      .then((r) => show(r?.answers))
      .catch(() => warn(true));
  }, []);
  async function persist(rows: QuizAnswer[]) {
    warn(false);
    try {
      const attempts = db.table("quizAttempts");
      const id = await attempts.add({
        quizId: "fermi-timed",
        moduleId: "M7-SCALE",
        answers: rows,
        score: scoreQuiz(rows).score,
        attemptedAtMs: Date.now(),
      });
      show((await attempts.get(id)).answers);
    } catch {
      warn(true);
    }
  }
  function finish(state: Mode, rows: QuizAnswer[]) {
    if (busy.current) return;
    busy.current = true;
    set(state);
    tick(0);
    void persist(rows);
  }
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => {
      const diff = deadline.current - Date.now();
      if (diff <= 0) finish("locked", answers);
      else tick(diff);
    }, 200);
    return () => clearInterval(timer);
  }, [running, answers]);
  return (
    <section
      data-testid="fermi-session"
      data-state={mode}
      data-total="10"
      data-answered={answers.length}
    >
      <h3>時間を計って見積もる</h3>
      <p>
        10問を15分で解きます。時間が切れるとそこまでの回答を記録します。途中でページを離れると記録されません。
      </p>
      {!running && (
        <button
          data-testid="fermi-start"
          onClick={() => {
            deadline.current = Date.now() + 900000;
            tick(900000);
            busy.current = false;
            record([]);
            tell(undefined);
            show(undefined);
            rotate(Math.floor(Math.random() * templates.length));
            set("running");
          }}
        >
          15分の練習を始める
        </button>
      )}
      {mode !== "idle" && (
        <p data-testid="fermi-timer" data-remaining-ms={remaining}>
          {running
            ? "残り " +
              Math.floor(remaining / 60000) +
              "分 " +
              Math.floor((remaining / 1000) % 60) +
              "秒"
            : mode === "locked"
              ? "時間になりました。"
              : "10問を解き終えました。"}
        </p>
      )}
      {feedback && (
        <p
          data-testid="fermi-feedback"
          role="status"
          data-verdict={feedback.verdict}
        >
          {messages[feedback.verdict]} {feedback.text}
        </p>
      )}
      {(running || mode === "locked") && (
        <form
          key={question.id}
          data-testid="fermi-question"
          data-index={answers.length + 1}
          data-template-id={question.id}
          onSubmit={(e) => {
            e.preventDefault();
            if (!running || busy.current) return;
            if (Date.now() >= deadline.current) {
              finish("locked", answers);
              return;
            }
            const d = new FormData(e.currentTarget);
            const amount = readDecimal(d.get("amount"));
            if (!Number.isFinite(amount)) {
              tell({
                verdict: "rejected",
                text: "見積もりは十進数で記入してください。例　13,000",
              });
              return;
            }
            const { verdict } = gradeEstimate({
              answer: amount,
              unit: String(d.get("unit")),
              assumption: String(d.get("reason")),
              expected: question.answer,
              expectedUnit: question.unit,
            });
            tell({
              verdict,
              text:
                verdict === "rejected"
                  ? "前提を記入してください。"
                  : "問" +
                    (answers.length + 1) +
                    " の目安は " +
                    Number(question.answer.toPrecision(5)) +
                    " " +
                    question.unit +
                    " です。",
            });
            if (verdict === "rejected") return;
            const next: QuizAnswer[] = [
              ...answers,
              {
                itemId: question.id,
                correct: verdict === "correct",
                confidence:
                  d.get("fermi-confidence") === "sure" ? "sure" : "unsure",
              },
            ];
            record(next);
            if (next.length === 10) finish("finished", next);
          }}
        >
          <fieldset disabled={!running}>
            <legend>
              問 {answers.length + 1}　{question.title}
            </legend>
            <p>
              {question.prompt.replace(/\{(\w+)\}/g, (_, key: string) =>
                String(Reflect.get(question.params, key)),
              )}
            </p>
            <p>{question.assumptions.join(" ")}</p>
            <label>
              見積もり
              <input name="amount" data-testid="fermi-answer" />
            </label>
            <label>
              単位（{question.unit}）
              <input name="unit" data-testid="fermi-unit" />
            </label>
            <label>
              計算の前提
              <textarea name="reason" data-testid="fermi-assumption" />
            </label>
            <Confidence name="fermi-confidence" required />
            <button data-testid="fermi-submit">答えを記録</button>
          </fieldset>
        </form>
      )}
      {saved && <Calibration answers={saved} />}
      {failed && (
        <p role="alert">
          記録にアクセスできません。
          {answers.length > 0 && (
            <button onClick={() => persist(answers)}>再保存</button>
          )}
        </p>
      )}
    </section>
  );
}
