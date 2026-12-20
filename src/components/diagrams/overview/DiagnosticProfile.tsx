import type { DiagnosticRoute } from "../../../domain/curriculum/diagnostic-router";

export function confidenceCounts(
  answers: readonly { correct: boolean; confidence?: "sure" | "unsure" }[],
  total: number,
) {
  let certain = 0,
    unsure = 0,
    unrated = 0,
    overconfident = 0;
  for (const a of answers) {
    if (a.correct) {
      if (a.confidence === "sure") certain++;
      else if (a.confidence === "unsure") unsure++;
      else unrated++;
    } else if (a.confidence === "sure") overconfident++;
  }
  return {
    certain,
    unsure,
    unrated,
    missed: total - certain - unsure - unrated,
    overconfident,
  };
}
export default function DiagnosticProfile({
  route,
  counts,
}: {
  route: DiagnosticRoute;
  counts: ReturnType<typeof confidenceCounts>;
}) {
  const scores = route.perModule;
  const angleStep = (2 * Math.PI) / scores.length;
  function point(i: number, r: number) {
    const angle = i * angleStep;
    return { x: 140 + r * Math.sin(angle), y: 140 - r * Math.cos(angle) };
  }
  const vertices = scores.map(({ correct, total }, i) =>
    point(i, total ? (98 * correct) / total : 0),
  );
  const polygon = (points: ReturnType<typeof point>[]) =>
    points.map(({ x, y }) => x + "," + y).join(" ");
  const start = scores.findIndex((s) => s.moduleId === route.startModuleId);
  const groups = [
    ["certain", "確信習得", "自信あり正解", counts.certain],
    [
      "reinforce",
      "要補強",
      "迷って正解" + (counts.unrated ? "・自信度未選択の正解" : ""),
      counts.unsure + counts.unrated,
    ],
    ["missed", "未習得", "誤答・未回答", counts.missed],
  ] as const;
  return (
    <div className="profile-grid">
      <div>
        <h3>モジュール別正答率</h3>
        <svg
          viewBox="0 0 280 280"
          width="280"
          role="img"
          aria-label="正答率のレーダー図。中心は0%、破線は50%、外周は100%。各章の正解数は下の一覧に記載。"
          data-testid="diagnostic-radar"
        >
          {[0.5, 1].map((r) => (
            <polygon
              key={r}
              points={polygon(scores.map((_, i) => point(i, 98 * r)))}
              fill="none"
              stroke="var(--color-ink-muted)"
              strokeDasharray={r === 1 ? undefined : "4 4"}
            />
          ))}
          {scores.map((s, i) => (
            <line
              key={s.moduleId}
              x1="140"
              y1="140"
              x2={point(i, 98).x}
              y2={point(i, 98).y}
              stroke="var(--color-border-strong)"
            />
          ))}
          <polygon
            points={polygon(vertices)}
            fill="var(--color-accent)"
            fillOpacity=".16"
            stroke="var(--color-accent)"
            strokeWidth="2"
          />
          {scores.map((s, i) => (
            <g key={s.moduleId}>
              <circle
                cx={vertices[i]!.x}
                cy={vertices[i]!.y}
                r="3"
                fill="var(--color-accent)"
              />
              <text
                {...point(i, 121)}
                textAnchor="middle"
                dy=".35em"
                fontWeight="600"
                fill={start === i ? "var(--color-warning)" : "var(--color-ink)"}
                textDecoration={start === i ? "underline" : undefined}
              >
                M{i + 1}
              </text>
            </g>
          ))}
          {start >= 0 && (
            <circle
              cx={vertices[start]!.x}
              cy={vertices[start]!.y}
              r="6"
              fill="none"
              stroke="var(--color-warning)"
              strokeWidth="3"
            />
          )}
        </svg>
        <small>
          中心 0% · 破線 50% · 外周 100%
          <br />
          {start >= 0
            ? "丸と下線は推奨開始章 M" + (start + 1)
            : "全章で基準達成"}
        </small>
      </div>
      <div>
        <h3>自信度と正誤</h3>
        <div
          className="confidence-bar"
          data-testid="confidence-bar"
          aria-hidden="true"
        >
          {groups.map(([id, , , n]) => (
            <span key={id} className={id} style={{ flex: n }} />
          ))}
        </div>
        {groups.map(([id, label, detail, n]) => (
          <p key={id}>
            <b>
              <i className={id} />
              {label}　{n} 問
            </b>
            <br />
            <small>{detail}</small>
          </p>
        ))}
        {counts.unrated > 0 && (
          <small>
            要補強の内訳は「迷った」が {counts.unsure} 問、自信度未選択が{" "}
            {counts.unrated} 問です。
          </small>
        )}
        <p>自信あり誤答（過信） {counts.overconfident} 問</p>
        <small>今回の回答に基づく目安です。過信は未習得の内数です。</small>
      </div>
    </div>
  );
}
