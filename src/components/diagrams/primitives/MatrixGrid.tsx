import { DiagramDefs } from "../DiagramDefs";
import { DiagramError } from "../DiagramError";

export function MatrixGrid({
  id,
  rows,
  selected,
  column,
}: {
  id: string;
  rows: readonly (readonly (number | null)[])[];
  selected?: number;
  column?: number;
}) {
  const cols = rows[0]?.length;
  if (!cols || rows.some((row) => row.length !== cols)) return <DiagramError />;
  const peak =
    rows.flat().reduce<number>((m, n) => Math.max(m, Math.abs(n ?? 0)), 0) || 1;
  return (
    <svg
      aria-hidden="true"
      viewBox={"0 0 " + cols * 64 + " " + rows.length * 34}
    >
      <DiagramDefs id={id} />
      {rows.map((row, i) => (
        <g key={i} transform={"translate(0 " + i * 34 + ")"}>
          {row.map((n, j) => (
            <g key={j} transform={"translate(" + j * 64 + " 0)"}>
              <rect
                x="1"
                y="1"
                width="62"
                height="32"
                fill={
                  n === null
                    ? "url(#" + id + "-hatch)"
                    : n < 0
                      ? "var(--color-warning)"
                      : "var(--color-accent)"
                }
                fillOpacity={n === null ? 0.45 : (Math.abs(n) / peak) * 0.32}
                stroke={
                  selected === i && j === column
                    ? "var(--color-accent)"
                    : selected === i
                      ? "var(--color-key)"
                      : "var(--color-border-strong)"
                }
                strokeWidth={selected === i ? 2 : 1}
                strokeDasharray={
                  selected === i && j !== column ? "5 2" : undefined
                }
              />
              <text x="32" y="22" fontSize="12" textAnchor="middle">
                {n === null ? "×" : Number(n.toPrecision(3))}
              </text>
            </g>
          ))}
        </g>
      ))}
    </svg>
  );
}
