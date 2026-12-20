import DiagnosticProfile, {
  confidenceCounts,
} from "./diagrams/overview/DiagnosticProfile";
import { useState } from "react";
import { questions } from "../content/quizzes/diagnostic-30q.json";
import {
  routeDiagnostic,
  type DiagnosticRoute,
} from "../domain/curriculum/diagnostic-router";
import { course } from "../domain/curriculum/course";
import { db } from "../stores/session";
import { scoreQuiz } from "../domain/assessment/quiz-scorer";
import { pathFor } from "../paths";

export function Confidence({
  name,
  required = false,
}: {
  name: string;
  required?: boolean;
}) {
  return (
    <div className="row">
      <label>
        <input type="radio" value="sure" required={required} name={name} />
        自信あり
      </label>
      <label>
        <input type="radio" name={name} value="unsure" />
        迷った
      </label>
    </div>
  );
}
export default function Diagnostic() {
  const [route, set] = useState<
      DiagnosticRoute & { counts: ReturnType<typeof confidenceCounts> }
    >(),
    [error, warn] = useState(false),
    [unratedCount, countUnrated] = useState(0);
  const target = course.find((m) => m.id === route?.startModuleId);
  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault();
        const form = new FormData(e.currentTarget);
        const answers = questions
          .filter((q) => form.has("diag-" + q.id))
          .map((q) => ({
            itemId: q.id,
            correct: form.get("diag-" + q.id) === String(q.correctIndex),
            confidence:
              form.get("diag-confidence-" + q.id) === "sure"
                ? ("sure" as const)
                : ("unsure" as const),
          }));
        const unrated = answers
          .filter((a) => !form.has("diag-confidence-" + a.itemId))
          .map((a) => a.itemId);
        const result = routeDiagnostic(questions, answers);
        try {
          await db.transaction("rw", ["quizAttempts", "meta"], async () => {
            const attempt = await db.table("quizAttempts").add({
              moduleId: "DIAGNOSTIC",
              quizId: "diagnostic-30q",
              attemptedAtMs: Date.now(),
              score: scoreQuiz(answers).score,
              answers,
            });
            // The v1 export requires a binary confidence. Keep missing responses
            // distinct from an explicit "unsure" without changing the record shape.
            if (unrated.length)
              await db.table("meta").put({
                key: "diagnostic.unrated." + attempt,
                value: JSON.stringify(unrated),
              });
            await db
              .table("meta")
              .put({ key: "diagnostic.start", value: result.startModuleId });
          });
          warn(false);
          countUnrated(unrated.length);
          set({
            ...result,
            counts: confidenceCounts(
              answers.map((a) =>
                unrated.includes(a.itemId) ? { correct: a.correct } : a,
              ),
              questions.length,
            ),
          });
        } catch {
          warn(true);
        }
      }}
    >
      {questions.map((q, i) => (
        <fieldset data-testid="diagnostic-item" data-item-id={q.id} key={q.id}>
          <legend>
            {i + 1}. {q.prompt}
          </legend>
          {q.choices.map((c, j) => (
            <label key={c}>
              <input type="radio" name={"diag-" + q.id} value={j} />
              {c}
            </label>
          ))}
          <Confidence name={"diag-confidence-" + q.id} />
        </fieldset>
      ))}
      <button className="primary" data-testid="diagnostic-submit">
        開始地点を調べる
      </button>
      {error && (
        <p role="alert">
          診断結果を保存できませんでした。ブラウザーの保存設定を確認して再送信してください。
        </p>
      )}
      {route && (
        <section
          aria-live="polite"
          data-testid="diagnostic-result"
          data-start={route.startModuleId}
          data-correct-count={route.perModule.reduce(
            (n, r) => n + r.correct,
            0,
          )}
        >
          <h2>ここから始めましょう</h2>
          {unratedCount > 0 && (
            <p>
              回答したうち、自信を選ばなかった {unratedCount}{" "}
              問は「迷った」と区別して記録しました。
            </p>
          )}
          <a
            className="primary"
            data-testid="diagnostic-start-link"
            href={pathFor(target ? "learn/" + target.slug : "capstone")}
          >
            {target?.title ?? "最終課題"}へ進む
          </a>
          <DiagnosticProfile route={route} counts={route.counts} />
          <ol>
            {route.perModule.map((r, i) => (
              <li
                data-testid="diagnostic-module-score"
                key={r.moduleId}
                data-module-id={r.moduleId}
                data-correct={r.correct}
                data-total={r.total}
                data-cleared={r.cleared}
              >
                {course[i]!.title}　{r.correct} / {r.total} 問正解　
                {r.cleared ? "基準達成" : "要確認"}
              </li>
            ))}
          </ol>
        </section>
      )}
    </form>
  );
}
