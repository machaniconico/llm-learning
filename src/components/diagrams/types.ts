export const strokes = {
  solid: { stroke: "var(--color-accent)" },
  dashed: { stroke: "var(--color-key)", strokeDasharray: "7 4" },
  dotted: { stroke: "var(--color-value)", strokeDasharray: "2 3" },
  heavy: {
    stroke: "var(--color-warning)",
    strokeDasharray: "10 4",
    strokeWidth: 3,
  },
};
export type LineStyle = keyof typeof strokes;
export type LegendItem = { style: LineStyle; label: string };
export type Point = { x: number; y: number };
