import { strokes } from "../types";
export const candidate = (i: number) => String.fromCharCode(65 + i);
export const percent = (value: number) => (100 * value).toFixed(2) + "%";
export function ProbabilityBars({
  values,
  order,
  reference,
  threshold,
  excluded = [],
}: {
  values: number[];
  order: number[];
  reference?: number[];
  threshold?: number;
  excluded?: number[];
}) {
  return (
    <svg viewBox={"0 0 344 " + (36 + order.length * 36)} aria-hidden="true">
      <text x="32" y="16">
        0
      </text>
      <text x="248" y="16" textAnchor="end">
        100%
      </text>
      {order.map((i, row) => {
        const removed = excluded.includes(i);
        return (
          <g key={i} transform={"translate(0 " + (40 + 36 * row) + ")"}>
            <text x="8" y="5">
              {candidate(i)}
            </text>
            <path
              d="M32 0h216"
              stroke="var(--color-diagram-track)"
              strokeWidth="12"
            />
            <path
              d={"M32 0h" + 216 * values[i]!}
              strokeWidth="12"
              {...(removed ? strokes.dashed : strokes.solid)}
            />
            {reference && (
              <path
                d={"M32 11h" + 216 * reference[i]!}
                strokeWidth="3"
                {...strokes.dashed}
              />
            )}
            <text x="338" y="5" textAnchor="end">
              {removed ? "除外" : percent(values[i]!)}
            </text>
          </g>
        );
      })}
      {threshold !== undefined && (
        <path
          d={"M" + (32 + 216 * threshold) + " 24v" + order.length * 36}
          {...strokes.heavy}
        />
      )}
    </svg>
  );
}
