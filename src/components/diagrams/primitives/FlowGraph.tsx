import { DiagramDefs } from "../DiagramDefs";
import { strokes, type LineStyle, type Point } from "../types";

type Node = Point & { label: string; detail?: string; active?: boolean };
type Edge = {
  path: string;
  style: LineStyle;
  reverse?: boolean;
  pending?: boolean;
  annotation?: Point & { text: string };
};
export function FlowGraph({
  id,
  nodes,
  edges,
  viewBox,
}: {
  id: string;
  nodes: Node[];
  edges: Edge[];
  viewBox: string;
}) {
  return (
    <svg viewBox={viewBox} aria-hidden="true" textAnchor="middle">
      <DiagramDefs id={id} />
      {edges.map(({ path, style, reverse, pending, annotation }, i) => {
        const arrow = pending ? undefined : "url(#" + id + "-" + style + ")";
        return (
          <g key={i}>
            <path
              d={path}
              fill="none"
              strokeWidth="2"
              {...strokes[style]}
              stroke={
                pending ? "var(--color-border-strong)" : strokes[style].stroke
              }
              markerStart={reverse ? arrow : undefined}
              markerEnd={reverse ? undefined : arrow}
            />
            {annotation && (
              <text
                x={annotation.x}
                y={annotation.y}
                fill={strokes[style].stroke}
              >
                {annotation.text}
              </text>
            )}
          </g>
        );
      })}
      {nodes.map(({ x, y, label, detail, active }) => (
        <g key={label} transform={"translate(" + x + " " + y + ")"}>
          <rect
            x="-38"
            y="-24"
            width="76"
            height="48"
            rx="5"
            fill="var(--color-recessed)"
            stroke={active ? "var(--color-accent)" : "var(--color-ink-muted)"}
            strokeWidth={active ? 2 : 1}
          />
          <text y={detail ? -4 : 5}>{label}</text>
          {detail && (
            <text y="15" fill="var(--color-value)">
              {detail}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}
