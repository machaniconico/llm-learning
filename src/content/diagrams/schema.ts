export type DiagramMeta = {
  id: string;
  slug: string;
  stage: string;
  title: string;
  mathIds: readonly string[];
  notationIds: readonly string[];
  source: "concept" | "numerics" | "fixture" | "learner";
};
