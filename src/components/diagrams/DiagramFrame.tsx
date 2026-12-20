import type { ReactNode } from "react";
import type { DiagramMeta } from "../../content/diagrams/schema";
import { DiagramControls } from "./DiagramControls";
import { DiagramCaption } from "./DiagramCaption";
import { DiagramLegend } from "./DiagramLegend";
import { DiagramError } from "./DiagramError";
import type { LegendItem } from "./types";

type FrameProps = {
  meta: DiagramMeta;
  children: ReactNode;
  caption: ReactNode;
  legend: LegendItem[];
  controls?: ReactNode;
  dataTable?: ReactNode;
  plotted?: readonly number[];
  fixture?: string;
};
export function DiagramFrame({
  meta,
  children,
  caption,
  legend,
  controls,
  dataTable,
  plotted,
  fixture,
}: FrameProps) {
  const { id, title, source } = meta;
  const live = source === "numerics" || source === "fixture";
  if (
    live &&
    (!plotted?.length ||
      !plotted.every(Number.isFinite) ||
      (source === "fixture" && !fixture))
  )
    return <DiagramError />;
  return (
    <figure
      className="diagram-frame"
      id={id}
      data-diagram-id={id}
      data-testid={(live ? "live" : source) + "-diagram"}
      data-source={source}
      data-plotted={JSON.stringify(plotted)}
      data-fixture={fixture}
      aria-label={title}
    >
      <div className="diagram-heading">
        <span>{id}</span>
        <strong>{title}</strong>
      </div>
      <div className="diagram-stage">{children}</div>
      <DiagramControls>
        <DiagramLegend items={legend} />
        {controls}
      </DiagramControls>
      <DiagramCaption>
        {caption}
        {dataTable}
      </DiagramCaption>
    </figure>
  );
}
