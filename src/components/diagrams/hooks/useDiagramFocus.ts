import { useEffect } from "react";
import { useStore } from "@nanostores/react";
import {
  $diagramFocus,
  clearDiagramFocus,
  type DiagramFocus,
} from "../../../stores/diagram-focus";

export function useDiagramFocus(target: DiagramFocus) {
  const active = useStore($diagramFocus)?.diagramId === target.diagramId;
  const { diagramId, mathId, step, notationId, codeId } = target;
  useEffect(() => () => clearDiagramFocus(diagramId), [diagramId]);
  useEffect(() => {
    if (!active) return;
    $diagramFocus.set({ diagramId, mathId, step, notationId, codeId });
    const block = document.querySelector(
      '[data-math-id="' + CSS.escape(mathId) + '"]',
    );
    const element =
      step === undefined
        ? undefined
        : block?.querySelectorAll('[data-testid="math-steps"] li')[step];
    block?.classList.add("diagram-linked");
    element?.classList.add("diagram-linked");
    return () => {
      block?.classList.remove("diagram-linked");
      element?.classList.remove("diagram-linked");
    };
  }, [active, diagramId, mathId, step, notationId, codeId]);
  return {
    onFocus: () => $diagramFocus.set(target),
    onBlur: () => clearDiagramFocus(diagramId),
  };
}
