import { scaleLinear } from "d3-scale";
import { strokes } from "../types";
import { DiagramError } from "../DiagramError";
export function IntervalPlot({
  intervals,
  reference,
  domain,
  labels,
}: {
  intervals: { low: number; estimate: number; high: number }[];
  reference?: number;
  domain?: [number, number];
  labels?: string[];
}) {
  if (!intervals.length) return <DiagramError />;
  const bounds = intervals.flatMap((i) => [i.low, i.high]);
  if (reference !== undefined) bounds.push(reference);
  const x = scaleLinear()
    .domain(domain ?? [Math.min(...bounds), Math.max(...bounds)])
    .range([labels ? 70 : 12, 298]);
  const height = intervals.length * 26;
  return (
    <svg aria-hidden="true" viewBox={"0 0 320 " + (height + (domain ? 20 : 0))}>
      {domain &&
        [domain[0], (domain[0] + domain[1]) / 2, domain[1]].map((t) => (
          <text
            key={t}
            x={x(t)}
            y={height + 15}
            textAnchor="middle"
            fontSize="13"
          >
            {Math.round(t * 100)}%
          </text>
        ))}
      {reference !== undefined && (
        <line
          x1={x(reference)}
          x2={x(reference)}
          y2={height}
          {...strokes.dotted}
        />
      )}
      {intervals.map(({ low, high, estimate }, i) => {
        const missed =
          reference !== undefined && (reference < low || reference > high);
        return (
          <g key={i} transform={"translate(0 " + (13 + i * 26) + ")"}>
            {labels && (
              <text x="2" y="5" fontSize="13">
                {labels[i]}
              </text>
            )}
            <line
              x1={x(low)}
              x2={x(high)}
              strokeWidth="2"
              {...(missed ? strokes.dashed : strokes.solid)}
            />
            <circle cx={x(estimate)} r="4" fill="var(--color-ink)" />
          </g>
        );
      })}
    </svg>
  );
}
