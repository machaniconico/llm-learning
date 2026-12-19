import { atom } from "nanostores";
import { parseTrack, type TrackId } from "../curriculum/tracks";
export const $track = atom<TrackId>("unified"),
  $notationInspector = atom<string | null>(null),
  $srsDue = atom(0);
export function setTrack(value: string) {
  const t = parseTrack(value);
  if (t === value) $track.set(t);
}
export const pinNotation = (id: string) => $notationInspector.set(id);
export const clearNotation = () => $notationInspector.set(null);
export function setSrsDue(n: number) {
  if (Number.isFinite(n)) $srsDue.set(Math.max(0, Math.floor(n)));
}
