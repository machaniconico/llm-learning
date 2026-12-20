import type { ScaleLinear } from "d3-scale";
type Scale = Pick<ScaleLinear<number, number>, "ticks" | "range"> &
  ((v: number) => number);
export function ChartAxis({
  x,
  y,
  tickGap = 6,
  xTicks = x.ticks(4),
  yTicks = y.ticks(4),
}: {
  x: Scale;
  y: Scale;
  tickGap?: number;
  xTicks?: number[];
  yTicks?: number[];
}) {
  const [left, right] = x.range(),
    [bottom, top] = y.range();
  return (
    <g fontSize="12" fill="var(--color-ink-muted)">
      {yTicks.map((t) => (
        <g key={t}>
          <path
            d={"M" + left + " " + y(t) + "H" + right}
            stroke="var(--color-diagram-track)"
          />
          <text x={left! - tickGap} y={y(t) + 4} textAnchor="end">
            {t}
          </text>
        </g>
      ))}
      <path
        d={"M" + left + " " + top + "V" + bottom + "H" + right}
        stroke="var(--color-ink-muted)"
        fill="none"
      />
      {xTicks.map((t) => (
        <text key={t} x={x(t)} y={bottom! + 10 + tickGap} textAnchor="middle">
          {t}
        </text>
      ))}
    </g>
  );
}
