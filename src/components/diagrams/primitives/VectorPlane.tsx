import { DiagramDefs } from "../DiagramDefs";
import { strokes, type Point, type LineStyle } from "../types";
import { DiagramError } from "../DiagramError";
export function VectorPlane({
  id,
  vectors,
  limit,
  extent = 0,
}: {
  id: string;
  vectors: (Point & { style: LineStyle })[];
  limit?: number;
  extent?: number;
}) {
  if (!vectors.length) return <DiagramError />;
  const scale =
    100 /
    (Math.max(
      extent,
      limit ?? 0,
      ...vectors.map((v) => Math.hypot(v.x, v.y)),
    ) || 1);
  return (
    <svg aria-hidden="true" viewBox="-115 -115 230 230">
      <DiagramDefs id={id} />
      <path d="M-110 0H110M0 -110V110" stroke="var(--color-ink-muted)" />
      {limit !== undefined && (
        <circle r={limit * scale} fill="none" {...strokes.dashed} />
      )}
      {vectors
        .filter((v) => v.x !== 0 || v.y !== 0)
        .map(({ x, y, style }, i) => (
          <line
            key={i}
            x2={x * scale}
            y2={-y * scale}
            strokeWidth="2"
            {...strokes[style]}
            markerEnd={"url(#" + id + "-" + style + ")"}
          />
        ))}
    </svg>
  );
}
