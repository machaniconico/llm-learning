import { useEffect, useState } from "react";
import { Check } from "lucide-react";
import { course } from "../../../domain/curriculum/course";
import {
  DAY_MS,
  evaluateLadder,
  type LadderStage,
} from "../../../domain/progress/mastery-fsm";
import { empty, type ProgressRow } from "../../../stores/session";
import { pathFor } from "../../../paths";

const stages = [
  ["derive", "導出", "derive"],
  ["implement", "実装", "implement"],
  ["debug", "診断", "break"],
  ["estimate", "見積もり", "estimate-defend"],
  ["defend", "設計", "estimate-defend"],
  ["quiz", "チェック", "estimate-defend"],
] as const satisfies readonly [LadderStage, string, string][];

export function masteryMatrix(rows: ProgressRow[]) {
  return course.map((m) => {
    const progress = rows.find((row) => row.moduleId === m.id);
    const { missing } = evaluateLadder(progress?.ladder ?? empty);
    const lesson = pathFor("learn/" + m.slug);
    const cells = stages.map(([key, label, anchor]) => ({
      key,
      label,
      done: !missing.includes(key),
      href: lesson + "#stage-" + anchor,
    }));
    const period = (progress?.state === "passed" ? 7 : 30) * DAY_MS;
    const due =
      progress?.enteredAtMs != null ? progress.enteredAtMs + period : null;
    return { m, progress, missing, cells, lesson, period, due };
  });
}
export default function MasteryHeatmap({
  matrix,
}: {
  matrix: ReturnType<typeof masteryMatrix>;
}) {
  const [now, setNow] = useState(Date.now);
  const scheduled = matrix
    .filter((row) => row.due !== null)
    .sort((a, b) => a.due! - b.due!);
  useEffect(() => {
    if (!scheduled.length) return;
    const timer = setInterval(() => setNow(Date.now()), 60000);
    return () => clearInterval(timer);
  }, [scheduled.length]);
  return (
    <section className="mastery">
      <h2>習得マトリクス</h2>
      <p>チェックは達成済みです。破線のマスから未達成の課題に進めます。</p>
      <table data-testid="mastery-heatmap" aria-label="章別の達成状況">
        <thead>
          <tr>
            <th scope="col">章</th>
            {stages.map(([key, label]) => (
              <th scope="col" key={key}>
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map(({ m, cells }) => (
            <tr key={m.id}>
              <th scope="row" title={m.title}>
                M{m.number}
              </th>
              {cells.map((cell) => (
                <td key={cell.key}>
                  <a
                    href={cell.href}
                    data-done={cell.done}
                    aria-label={`M${m.number} ${m.title} ${cell.label} ${cell.done ? "達成済み" : "未達成"}`}
                  >
                    {cell.done && <Check size={18} aria-hidden="true" />}
                  </a>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {scheduled.length > 0 && (
        <>
          <h3>次の再テスト</h3>
          <p>バーが満ちると受験できます。</p>
          {scheduled.map(({ m, due, period, lesson }) => {
            const remaining = Math.max(0, due! - now);
            return (
              <a
                className="retest"
                key={m.id}
                href={lesson + "#stage-estimate-defend"}
              >
                M{m.number}　
                {new Date(due!).toLocaleString("ja-JP", {
                  dateStyle: "short",
                  timeStyle: "short",
                })}{" "}
                から ·{" "}
                {remaining
                  ? "あと" + Math.ceil(remaining / DAY_MS) + "日"
                  : "受験可能"}
                <span aria-hidden="true">
                  <i
                    style={{
                      width: Math.max(0, 1 - remaining / period) * 100 + "%",
                    }}
                  />
                </span>
              </a>
            );
          })}
        </>
      )}
    </section>
  );
}
