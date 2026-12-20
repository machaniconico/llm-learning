import { atom } from "nanostores";
export interface DiagramFocus {
  diagramId: string;
  mathId: string;
  step?: number;
  notationId?: string;
  codeId?: string;
}
export const $diagramFocus = atom<DiagramFocus | null>(null);
export function clearDiagramFocus(id: string) {
  if ($diagramFocus.get()?.diagramId === id) $diagramFocus.set(null);
}
