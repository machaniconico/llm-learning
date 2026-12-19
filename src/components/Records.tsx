import { useEffect, useState } from "react";

import { useStore } from "@nanostores/react";
import { Download } from "lucide-react";
import { db, $reviewQueue, $overview, empty } from "../stores/session";
import {
  exportAllData,
  importAllData,
  type ImportResult,
} from "../persistence/backup";
import { keyToRating, reviewCard, type SrsCard } from "../domain/srs/scheduler";
import { evaluateLadder, DAY_MS } from "../domain/progress/mastery-fsm";
import { reviewItems as items } from "./course-content";
import { course } from "../domain/curriculum/course";
import { lesson, pathFor } from "../paths";
export function Progress() {
  const [result, set] = useState<ImportResult>(),
    { rows } = useStore($overview, { ssr: "initial" });
  return (
    <>
      <h1>学習の進捗</h1>
      {course.map((m) => {
        const progress = rows.find((row) => row.moduleId === m.id);
        const { missing } = evaluateLadder(progress?.ladder ?? empty);
        const lesson = pathFor("learn/" + m.slug);
        return (
          <details className="module-progress" key={m.id} open={!!progress}>
            <summary>
              M{m.number}　{m.title}　{6 - missing.length} / 6
            </summary>
            <div data-radius="panel" className="panel">
              <strong>達成項目　{6 - missing.length} / 6</strong>
              <ul>
                {missing.map((k) => (
                  <li key={k}>
                    <a
                      href={
                        lesson +
                        "#stage-" +
                        {
                          derive: "derive",
                          implement: "implement",
                          debug: "break",
                          estimate: "estimate-defend",
                          defend: "estimate-defend",
                          quiz: "estimate-defend",
                        }[k]
                      }
                    >
                      {
                        {
                          derive: "導出",
                          implement: "実装",
                          debug: "診断",
                          estimate: "見積もり",
                          defend: "設計の説明",
                          quiz: "理解度チェック",
                        }[k]
                      }
                      に進む
                    </a>
                  </li>
                ))}
              </ul>
              {progress?.enteredAtMs != null && (
                <p>
                  {progress.state} · 次の再テストは{" "}
                  {new Date(
                    progress.enteredAtMs +
                      (progress.state === "passed" ? 7 : 30) * DAY_MS,
                  ).toLocaleDateString("ja-JP")}{" "}
                  から。
                  <a href={lesson + "#stage-estimate-defend"}>
                    理解度チェックへ
                  </a>
                </p>
              )}
            </div>
          </details>
        );
      })}
      <h2>バックアップ</h2>
      <p>
        学習記録はこのブラウザー内に保存されます。別の端末へ移すには JSON
        を保存してください。
      </p>
      <button
        data-testid="export-json"
        className="primary"
        onClick={async () => {
          const link = document.createElement("a");
          link.href = URL.createObjectURL(
            new Blob([await exportAllData(db)], { type: "application/json" }),
          );
          link.download = "llm-learning.json";
          link.click();
          setTimeout(() => URL.revokeObjectURL(link.href), 5000);
        }}
      >
        <Download />
        JSON を保存
      </button>
      <h3>記録の復元</h3>
      <p>
        古いバックアップで進捗と合格日時や達成項目が合わない場合は、復元できません。
        元のブラウザーで JSON
        を保存し直してください。書き出すコピーでは、合格を確認できない記録を学習中に戻し、合格前の日時を空にします。達成項目と元の保存データはそのままです。
      </p>
      <label>
        読み込むと現在の記録をすべて置き換えます。
        <input
          type="file"
          accept=".json"
          data-testid="import-file"
          onChange={async (e) => {
            const file = e.target.files?.[0];
            if (file) set(await importAllData(db, await file.text()));
          }}
        />
      </label>
      {result && (
        <p
          role="status"
          data-testid="import-status"
          data-status={result.ok ? "ok" : "error"}
        >
          {result.ok ? "復元しました" : result.message}
        </p>
      )}
    </>
  );
}
export function Review() {
  const { due: cards, upcoming } = useStore($reviewQueue, { ssr: "initial" });
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        e.defaultPrevented ||
        e.isComposing ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        e.shiftKey ||
        (e.target instanceof Element &&
          e.target.closest(
            "input,textarea,select,[contenteditable],[role=dialog],[role=textbox]",
          )) ||
        document.querySelector('[role="dialog"]')
      )
        return;
      if (!e.repeat && keyToRating(e.key))
        document.getElementById("rate" + e.key)?.click();
    }
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, []);
  const card = cards[0],
    question = items.find((i) => i.id === card?.id);
  return (
    <>
      <h1>復習キュー</h1>
      <p>
        期限到来 {cards.length} 件 · 初回予定 {upcoming.length} 件
      </p>
      {upcoming.length > 0 && (
        <section
          data-testid="review-upcoming"
          data-radius="panel"
          className="panel"
        >
          <h2>初回の復習予定</h2>
          <p>
            下の日時から採点できます。復習済みの問題は、次の期限が来るとキューに戻ります。
          </p>
          <ul>
            {upcoming.map((c) => (
              <li key={c.id}>
                <strong>{c.id}</strong>　
                {items.find((i) => i.id === c.id)?.prompt}
                <br />
                {new Date(c.dueAtMs).toLocaleString("ja-JP")}
              </li>
            ))}
          </ul>
        </section>
      )}
      {card ? (
        <div
          data-testid="review-card"
          data-radius="panel"
          className="panel"
          key={card.id}
        >
          <h2>{question?.prompt ?? card.id}</h2>
          <details>
            <summary>答えを確認</summary>
            <p>
              {
                question?.choices.find((c) => c.id === question.correctChoiceId)
                  ?.text
              }
              　{question?.explanation}
            </p>
          </details>
          <p>思い出せた度合いを数字キーでも記録できます。</p>
          <div className="row">
            {["もう一度", "難しい", "正解", "簡単"].map((label, i) => (
              <button
                id={"rate" + (i + 1)}
                key={label}
                onClick={async () => {
                  await db.transaction(
                    "rw",
                    ["reviewCards", "reviewEvents"],
                    async () => {
                      const table = db.table<SrsCard>("reviewCards"),
                        current = await table.get(card.id);
                      if (!current || current.dueAtMs > Date.now()) return;
                      const result = reviewCard(
                        current,
                        keyToRating(String(i + 1))!,
                        Date.now(),
                      );
                      if (result.ok) {
                        await table.put(result.card);
                        await db.table("reviewEvents").add(result.event);
                      }
                    },
                  );
                }}
              >
                {i + 1}　{label}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div data-testid="review-empty" data-radius="panel" className="panel">
          <h2>いま復習する問題はありません。</h2>
          <p>間違えた問題と迷った問題が翌日からここに並びます。</p>
          <a href={lesson + "#stage-estimate-defend"}>理解度チェックに進む</a>
        </div>
      )}
    </>
  );
}
