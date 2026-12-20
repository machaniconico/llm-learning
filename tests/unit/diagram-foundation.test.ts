import { readFileSync } from "node:fs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import LessonDiagram from "../../src/components/LessonDiagram";
import { diagramCatalog } from "../../src/content/diagrams/catalog";
import { stepByKey } from "../../src/components/diagrams/hooks/useDiagramStep";
import {
  $diagramFocus,
  clearDiagramFocus,
} from "../../src/stores/diagram-focus";
import { DiagramFrame } from "../../src/components/diagrams/DiagramFrame";

it.each(["unknown", "constructor", "__proto__"])(
  "handles unregistered calculation %s before evaluation",
  (kind) => {
    const html = renderToStaticMarkup(
      createElement(LessonDiagram, {
        kind,
        variable: "a",
        settings: [3],
        inputs: {},
        caption: "面積",
        id: "test",
      }),
    );
    expect(html).toContain('role="alert"');
    expect(html).toContain("面積");
    expect(html).not.toContain("live-diagram");
  },
);
it("uses unique M1 through Mini-Capstone IDs and known lesson references", () => {
  expect(diagramCatalog).toHaveLength(27);
  expect(new Set(diagramCatalog.map((d) => d.id)).size).toBe(
    diagramCatalog.length,
  );
  expect(diagramCatalog.map((d) => d.id)).toEqual([
    "M1-01",
    "M1-02",
    "M1-03",
    "M2-01",
    "M2-02",
    "M2-03",
    "M3-01",
    "M3-02",
    "M3-03",
    "M4-01",
    "M4-02",
    "M4-03",
    "M5-01",
    "M5-02",
    "M5-03",
    "M6-01",
    "M6-02",
    "M6-03",
    "M7-01",
    "M7-02",
    "M7-03",
    "M8-01",
    "M8-02",
    "M8-03",
    "CAP-01",
    "CAP-02",
    "CAP-03",
  ]);
  for (const d of diagramCatalog) {
    const mdx = readFileSync("src/content/modules/" + d.slug + ".mdx", "utf8");
    expect(mdx).toContain('id="' + d.stage + '"');
    for (const id of d.mathIds)
      expect(mdx).toContain('data-math-id="' + id + '"');
    for (const id of d.notationIds)
      expect(mdx).toContain('data-notation-id="' + id + '"');
  }
});
it("clamps keyboard navigation and supports both endpoints", () => {
  expect(stepByKey(0, 4, "ArrowLeft")).toBe(0);
  expect(stepByKey(3, 4, "ArrowRight")).toBe(3);
  expect(stepByKey(2, 4, "ArrowLeft")).toBe(1);
  expect(stepByKey(1, 4, "ArrowRight")).toBe(2);
  expect(stepByKey(1, 4, "End")).toBe(3);
  expect(stepByKey(3, 4, "Home")).toBe(0);
  expect(stepByKey(0, 0, "End")).toBe(0);
  expect(stepByKey(2, 4, "Tab")).toBe(2);
});
it("clears only the diagram owning focus", () => {
  const focus = {
    diagramId: "M1-02",
    mathId: "reuse-gradient",
    step: 1,
    codeId: "backward",
  };
  $diagramFocus.set(focus);
  clearDiagramFocus("M1-03");
  expect($diagramFocus.get()).toEqual(focus);
  clearDiagramFocus(focus.diagramId);
  expect($diagramFocus.get()).toBeNull();
});
it.each(["numerics", "fixture", "learner", "concept"] as const)(
  "separates %s DOM metadata",
  (source) => {
    const html = renderToStaticMarkup(
      createElement(DiagramFrame, {
        meta: { ...diagramCatalog[0], source },
        legend: [],
        children: "図",
        caption: "説明",
        fixture: source === "fixture" ? "example" : undefined,
        plotted: [1, 3],
      }),
    );
    const kind =
      source === "numerics" || source === "fixture" ? "live" : source;
    expect(html).toContain('data-testid="' + kind + '-diagram"');
    expect(html).toContain('data-plotted="[1,3]"');
  },
);
