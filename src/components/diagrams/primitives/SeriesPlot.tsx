import { strokes } from "../types";
export function SeriesPlot({
  values,
  selected,
  line = false,
  reference,
}: {
  values: readonly number[];
  line?: boolean;
  selected?: number;
  reference?: readonly number[];
}) {
  if (
    !values.length ||
    !values.every(Number.isFinite) ||
    (reference &&
      (reference.length !== values.length || !reference.every(Number.isFinite)))
  )
    return null;
  const domain = reference ? [...values, ...reference] : values;
  const min = domain.reduce((m, v) => Math.min(m, v), 0),
    max = domain.reduce((m, v) => Math.max(m, v), 0);
  // Scale first so opposite finite extremes never overflow the range.
  const divisor = Number.isFinite(max - min) ? 1 : 2;
  const left = line ? 88 : 48;
  const y = (v: number) =>
      112 -
      92 *
        ((v / divisor - min / divisor) / (max / divisor - min / divisor || 1)),
    x = (i: number) => left + ((432 - left) * (i + 0.5)) / values.length;
  return (
    <svg viewBox="0 0 440 136" aria-hidden="true">
      {Array.from(new Set([max, min])).map((v, i) => (
        <g key={i}>
          <text
            fill="currentColor"
            x="1"
            y={y(v) + 4}
            fontSize={line ? 16 : 12}
          >
            {line
              ? String(v).length <= 8
                ? String(v)
                : v.toExponential(1)
              : Number(v.toPrecision(3))}
          </text>
          <path
            d={"M" + left + " " + y(v) + "H432"}
            stroke="var(--color-border-strong)"
          />
        </g>
      ))}
      <path d={"M" + left + " " + y(0) + "H432"} stroke="currentColor" />
      {line || reference || values.length > 14 ? (
        <>
          <polyline
            points={values.map((v, i) => x(i) + "," + y(v)).join(" ")}
            strokeWidth={2}
            fill="none"
            stroke="var(--color-accent)"
          />
          {line &&
            values.length <= 30 &&
            values.map((v, i) => (
              <circle
                key={i}
                cx={x(i)}
                cy={y(v)}
                r="3"
                fill={strokes.solid.stroke}
              />
            ))}
          {reference && (
            <>
              <polyline
                points={reference.map((v, i) => x(i) + "," + y(v)).join(" ")}
                strokeWidth="2"
                fill="none"
                {...strokes.dashed}
              />
              <text x={x(0)} y="130">
                0
              </text>
              <text x={x(values.length - 1)} y="130" textAnchor="end">
                {values.length - 1}
              </text>
              {selected !== undefined && values[selected] !== undefined && (
                <g>
                  <path
                    d={"M" + x(selected) + " 12V112"}
                    stroke="currentColor"
                  />
                  <circle
                    cx={x(selected)}
                    cy={y(values[selected]!)}
                    r="5"
                    fill={strokes.solid.stroke}
                  />
                  <circle
                    cx={x(selected)}
                    cy={y(reference[selected]!)}
                    r="7"
                    stroke={strokes.dashed.stroke}
                    strokeWidth="2"
                    fill="none"
                  />
                </g>
              )}
            </>
          )}
        </>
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
  );
}
