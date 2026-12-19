import { useEffect, useState } from "react";
import { z } from "zod";
import { loadFixture } from "./CourseKit";

// Only the training series belongs in the diagnosis. The separate test
// results are loaded by the prediction gate once a choice has been made.
const trace = z.object({
  losses: z.array(z.number().finite()).min(2).max(10000),
});
const schema = z.object({
  bugZoo: z.object({
    baseline: trace,
    cases: z.array(z.object({ record: trace })).length(8),
  }),
});
type TrainingSeries = z.infer<typeof schema>["bugZoo"];
export function useTrainingEvidence(enabled: boolean) {
  const [series, set] = useState<TrainingSeries>();
  const [failed, warn] = useState(false);
  const [attempt, reload] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    loadFixture<unknown>("m5-training-bugzoo", controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) set(schema.parse(data).bugZoo);
      })
      .catch(() => {
        if (!controller.signal.aborted) warn(true);
      });
    return () => controller.abort();
  }, [enabled, attempt]);
  return {
    series,
    retry: failed && (
      <p role="alert">
        訓練曲線の数値を読み込めませんでした。
        <button
          type="button"
          onClick={() => {
            warn(false);
            reload((n) => n + 1);
          }}
        >
          比較表を再読み込み
        </button>
      </p>
    ),
  };
}

export function TrainingEvidence({
  series,
  index,
}: {
  series: TrainingSeries;
  index: number;
}) {
  const current = series.cases[index]!.record.losses;
  const base = series.baseline.losses;
  const last = Math.min(current.length, base.length) - 1;
  const steps = [0, 1, 5, 10, 13, 19, 40, last].filter(
    (s, i, arr) => s <= last && arr.indexOf(s) === i,
  );
  return (
    <details>
      <summary>症例 {index + 1} の訓練損失を基準と比較</summary>
      <table>
        <caption>
          同じ段階での訓練損失。小さいほど訓練中の予測が良好です。
        </caption>
        <thead>
          <tr>
            <th>ステップ</th>
            <th>基準</th>
            <th>症例 {index + 1}</th>
          </tr>
        </thead>
        <tbody>
          {steps.map((step) => (
            <tr key={step}>
              <th scope="row">{step}</th>
              <td>{base[step]!.toPrecision(5)}</td>
              <td>{current[step]!.toPrecision(5)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}
