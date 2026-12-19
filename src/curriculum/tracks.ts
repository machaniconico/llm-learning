export type TrackId = "unified" | "research" | "systems";
export const UI_TRACK_IDS = ["unified", "research", "systems"] as const;

export const parseTrack = (v?: string | null): TrackId =>
  v === "systems" || v === "research" ? v : "unified";
export function applyTrackToUrl(url: string, track: TrackId) {
  const u = new URL(url);
  u.searchParams.set("track", track);
  return u.href;
}
