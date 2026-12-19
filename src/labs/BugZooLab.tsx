import { useState } from "react";
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { z } from "zod";
import { useMission } from "../components/CourseKit";
import { Fixture } from "./advanced/Fixture";
import { brief } from "./advanced/Fields";

const trace = z.object({
  losses: z.array(z.number().finite().nonnegative()).min(2).max(10000),
  divergedAtStep: z.number().int().nullable(),
});
const schema = z.object({
  bugZoo: z.object({
    baseline: trace,
    cases: z.array(z.object({ record: trace })).length(8),
  }),
});

function path(
  losses: number[],
  width: number,
  height: number,
  max: number,
  steps: number,
) {
  const y = scaleLinear().domain([0, max]).range([height, 0]);
  return (
    line<number>()
      .x((_, i) => (width * i) / (steps - 1))
      .y((v) => y(v))(losses) ?? ""
  );
}
function Curves({
  slug,
  data,
}: {
  slug: string;
  data: z.infer<typeof schema>["bugZoo"];
}) {
  const { mission, complete } = useMission(slug, [
    "調べる症例を一つ選ぶ",
    "基準の曲線を重ねる",
    "重ねたまま別の症例を選ぶ",
  ]);
  const [focus, select] = useState(0),
    [overlay, toggle] = useState(false),
    [first, remember] = useState(0);
  const records = [data.baseline, ...data.cases.map((c) => c.record)];
  const labels = records.map((_, i) =>
    i ? "症例 " + String(i).padStart(2, "0") : "基準",
  );
  const active = records[focus]!,
    baseline = data.baseline.losses;
  const showBoth = overlay && focus !== 0;
  const plotted = showBoth ? [...active.losses, ...baseline] : active.losses;
  const max = Math.max(...plotted) || 1;
  const steps = showBoth
    ? Math.max(active.losses.length, baseline.length)
    : active.losses.length;
  const [step, move] = useState(0);
  const index = Math.min(step, active.losses.length - 1);
  const limit = Math.max(...records.map((r) => Math.max(...r.losses))) || 1;
  const longest = Math.max(...records.map((r) => r.losses.length));
  return (
    <>
      {mission}
      <h3>訓練中の損失を追う</h3>
      <p>
        同じ初期条件で一か所だけ変えた学習記録です。小さな図はすべて同じ目盛りです。値は最後に記録した損失を示します。
      </p>
      <div className="case-list">
        {records.map(({ losses, divergedAtStep }, i) => (
          <div
            key={i}
            data-testid="bugzoo-curve"
            data-case-id={i ? "case-" + String(i).padStart(2, "0") : "baseline"}
            data-steps={losses.length}
            data-diverged-at-step={divergedAtStep ?? undefined}
            data-final-loss={losses.at(-1)}
          >
            <button
              data-testid="bugzoo-curve-focus"
              aria-pressed={focus === i}
              onClick={() => {
                select(i);
                if (!i) return;
                complete(0);
                if (overlay && first && first !== i) complete(2);
                if (!overlay || !first) remember(i);
              }}
            >
              {labels[i]}
              <svg viewBox="0 0 60 30" aria-hidden="true">
                <path
                  transform="translate(2 2)"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  fill="none"
                  d={path(losses, 56, 26, limit, longest)}
                />
              </svg>
              <small>
                最終 {brief(losses.at(-1)!)}
                {divergedAtStep !== null ? "（発散）" : ""}
              </small>
            </button>
          </div>
        ))}
      </div>
      <button
        role="switch"
        data-testid="bugzoo-overlay-baseline"
        aria-checked={overlay}
        aria-label="基準の重ね表示"
        onClick={() => {
          toggle(!overlay);
          if (!overlay) {
            complete(1);
            if (focus) remember(focus);
          }
        }}
      >
        基準の重ね表示　{overlay ? "オン" : "オフ"}
      </button>
      <figure
        className="series"
        data-testid="live-diagram"
        data-diagram-id="training-curves"
        data-source="fixture"
        data-fixture={slug}
        data-plotted={JSON.stringify(plotted)}
        aria-label={labels[focus] + "の学習曲線"}
      >
        <svg viewBox="0 0 390 208" aria-hidden="true">
          <g transform="translate(54 16)" fontSize="14">
            <path d="M0 0V160H316" className="axis" />
            <text textAnchor="end" x="-5" y="5">
              {Number(max.toPrecision(3))}
            </text>
            <text x="-5" textAnchor="end" y="162">
              0
            </text>
            <text x="0" y="182">
              0
            </text>
            <text textAnchor="end" x="316" y="182">
              {steps - 1}
            </text>
            <path
              d={path(active.losses, 316, 160, max, steps)}
              className="trace"
            />
            {showBoth && (
              <path
                d={path(baseline, 316, 160, max, steps)}
                className="reference-line"
              />
            )}
            <path
              d={"M" + (316 * index) / (steps - 1) + " 0v160"}
              className="axis"
            />
          </g>
        </svg>
        <figcaption>
          横軸はステップ、縦軸は訓練損失。実線は{labels[focus]}
          {showBoth ? "、破線は基準" : ""}です。
        </figcaption>
      </figure>
      <label>
        読み取るステップ　{index}
        <input
          type="range"
          min={0}
          max={active.losses.length - 1}
          value={index}
          onChange={(e) => move(e.target.valueAsNumber)}
        />
      </label>
      <p className="reading" aria-live="polite">
        {labels[focus]}　<strong>{brief(active.losses[index]!)}</strong>
        {showBoth &&
          baseline[index] !== undefined &&
          "　基準 " + brief(baseline[index])}
      </p>
      <p>
        損失が急に小さくなった例もあります。未知の文でも予測できるか、診断の段階で確かめましょう。
      </p>
    </>
  );
}
export default function BugZooLab({ slug }: { slug: string }) {
  return (
    <div className="lab workbook" data-testid="bugzoo-lab">
      <Fixture slug={slug} schema={schema}>
        {(data) => <Curves slug={slug} data={data.bugZoo} />}
      </Fixture>
    </div>
  );
}
