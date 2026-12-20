import { course } from "../../domain/curriculum/course";
import type { DiagramMeta } from "./schema";

export type ModuleNumber = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;
export function waveMeta(
  module: ModuleNumber,
  kind: "spot" | "shape" | "failure" | "triage" | "sensitivity" | "tradeoff",
  title: string,
): DiagramMeta {
  const design = kind === "sensitivity" || kind === "tradeoff";
  return {
    id: "M" + module + "-" + kind,
    slug: course[module - 1]!.slug,
    title,
    stage: design
      ? "stage-estimate-defend"
      : kind === "shape"
        ? "stage-implement"
        : "stage-break",
    source: design ? "numerics" : "concept",
    mathIds: [],
    notationIds: [],
  };
}
