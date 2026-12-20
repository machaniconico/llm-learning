import { strokes, type LegendItem } from "./types";
export function DiagramLegend({ items }: { items: readonly LegendItem[] }) {
  return (
    <div className="diagram-legend">
      {items.map(({ label, style }) => (
        <span key={label}>
          <svg aria-hidden="true" width="26" height="8" viewBox="0 0 26 8">
            <path d="M0 4H26" strokeWidth="2" {...strokes[style]} />
          </svg>
          {label}
        </span>
      ))}
    </div>
  );
}
