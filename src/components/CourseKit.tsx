import { SeriesPlot } from "./diagrams/primitives/SeriesPlot";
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
      <SeriesPlot values={values} selected={selected} />
      <figcaption>{caption}</figcaption>
    </figure>
  );
}
