import { useEffect, useState } from "react";
import { db } from "../stores/session";
import { pathFor } from "../paths";

interface LabRow {
  labId: string;
  missionStep: number;
  completed: boolean;
  state: Record<string, string | boolean | number>;
  updatedAtMs: number;
}
export async function updateLab(labId: string, values: LabRow["state"]) {
  return db.transaction("rw", "labProgress", async () => {
    const labs = db.table<LabRow, string>("labProgress");
    const previous = await labs.get(labId);
    const state = { ...previous?.state, ...values };
    const missionStep = [0, 1, 2].filter((i) => state["mission" + i]).length;
    const row = {
      labId,
      missionStep: Math.max(missionStep, previous?.missionStep ?? 0),
      completed: missionStep === 3 || !!previous?.completed,
      state,
      updatedAtMs: Date.now(),
    };
    await labs.put(row);
    return row;
  });
}
export function useMission(slug: string, steps: string[]) {
  const [done, set] = useState<LabRow>();
  const [failed, warn] = useState(false);
  useEffect(() => {
    void db
      .table<LabRow>("labProgress")
      .get(slug)
      .then((row) => set((prev) => prev ?? row))
      .catch(() => warn(true));
  }, [slug]);
  const complete = (i: number) => {
    if (done?.state["mission" + i]) return;
    void updateLab(slug, { ["mission" + i]: true })
      .then((row) => {
        set(row);
        warn(false);
      })
      .catch(() => warn(true));
  };
  const mission = (
    <div
      className="panel"
      data-radius="panel"
      data-testid="micro-mission"
      data-total-steps="3"
      data-completed-steps={done?.missionStep ?? 0}
      data-complete={done?.completed ?? false}
    >
      <strong>今日の実験　{done?.missionStep ?? 0} / 3</strong>
      <ol>
        {steps.map((s, i) => (
          <li key={s}>
            {s}{" "}
            {done?.state["mission" + i] && <strong className="v">達成</strong>}
          </li>
        ))}
      </ol>
      {failed && (
        <p role="alert">
          記録を保存できません。ブラウザーの保存設定を確認してください。
        </p>
      )}
    </div>
  );
  return { mission, complete };
}
export async function loadFixture<T>(
  slug: string,
  signal?: AbortSignal,
): Promise<T> {
  const r = await fetch(pathFor("fixtures/" + slug + ".json"), { signal });
  if (!r.ok) throw Error("実験データを読み込めません。");
  return r.json();
}
export function useFixture<T>(slug: string) {
  const [data, set] = useState<T | null>(null),
    [failed, warn] = useState(false),
    [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    loadFixture<T>(slug, controller.signal)
      .then((d) => {
        if (!controller.signal.aborted) set(d);
      })
      .catch(() => {
        if (!controller.signal.aborted) warn(true);
      });
    return () => controller.abort();
  }, [slug, attempt]);
  const error = data ? null : failed ? (
    <div role="alert">
      <p data-testid="lab-fixture-error">
        実験データを読み込めませんでした。接続を確認してください。
      </p>
      <button
        data-testid="lab-fixture-retry"
        onClick={() => {
          warn(false);
          retry((a) => a + 1);
        }}
      >
        もう一度読み込む
      </button>
    </div>
  ) : (
    <p role="status">実験データを読み込んでいます。</p>
  );
  return { data, error };
}
export function LiveDiagram({
  id,
  values,
  caption,
  fixture,
  selected,
}: {
  id: string;
  values: number[];
  caption: string;
  fixture?: string;
  selected?: number;
}) {
  if (!values.length || !values.every(Number.isFinite)) return null;
  const min = values.reduce((m, v) => Math.min(m, v), 0),
    max = values.reduce((m, v) => Math.max(m, v), 0);
  const y = (v: number) => 112 - 92 * ((v - min) / (max - min || 1)),
    x = (i: number) => 48 + (384 * (i + 0.5)) / values.length;
  return (
    <figure
      className="series"
      data-testid="live-diagram"
      data-diagram-id={id}
      data-source={fixture ? "fixture" : "numerics"}
      data-fixture={fixture}
      data-plotted={JSON.stringify(values)}
      aria-label={caption}
    >
      <svg viewBox="0 0 440 136" aria-hidden="true">
        {Array.from(new Set([max, min])).map((v, i) => (
          <g key={i}>
            <text fill="currentColor" x="1" y={y(v) + 4} fontSize="12">
              {Number(v.toPrecision(3))}
            </text>
            <path d={"M48 " + y(v) + "h384"} stroke="var(--color-border)" />
          </g>
        ))}
        <path d={"M48 " + y(0) + "h384"} stroke="currentColor" />
        {values.length > 14 ? (
          <polyline
            points={values.map((v, i) => x(i) + "," + y(v)).join(" ")}
            strokeWidth={2}
            fill="none"
            stroke="var(--color-accent)"
          />
        ) : (
          values.map((v, i) => (
            <g key={i}>
              {selected === i && (
                <path
                  d={"M" + (x(i) - 6) + " 123h12l-6 8z"}
                  fill="currentColor"
                />
              )}
              <path
                d={"M" + x(i) + " " + y(0) + "V" + y(v)}
                stroke={
                  selected === i
                    ? "var(--color-value)"
                    : v < 0
                      ? "var(--color-warning)"
                      : "var(--color-accent)"
                }
                strokeWidth={Math.min(32, 220 / values.length)}
              />
              {values.length <= 8 && (
                <text
                  x={x(i)}
                  y={v >= 0 ? y(v) - 6 : y(v) + 15}
                  textAnchor="middle"
                  fill="currentColor"
                  fontSize="13"
                >
                  {Number(v.toPrecision(3))}
                </text>
              )}
            </g>
          ))
        )}
      </svg>
      <figcaption>{caption}</figcaption>
    </figure>
  );
}
