import { beforeEach, describe, expect, it } from "vitest";
import {
  UI_TRACK_IDS,
  applyTrackToUrl,
  parseTrack,
} from "../../src/curriculum/tracks";
import {
  $notationInspector,
  $srsDue,
  $track,
  clearNotation,
  pinNotation,
  setSrsDue,
  setTrack,
} from "../../src/stores/learning-store";

describe("tracks", () => {
  it("exposes exactly three UI tracks", () => {
    expect([...UI_TRACK_IDS]).toEqual(["unified", "research", "systems"]);
  });

  it.each([
    ["unified", "unified"],
    ["research", "research"],
    ["systems", "systems"],
    ["post-training", "unified"],
    ["common", "unified"],
    ["Unified", "unified"],
    ["", "unified"],
    [null, "unified"],
    [undefined, "unified"],
  ])("parseTrack(%j) is %s", (input, expected) => {
    expect(parseTrack(input)).toBe(expected);
  });

  it("keeps hash, path and unrelated query when applying a track", () => {
    const url =
      "http://127.0.0.1:4321/llm-learning/learn/m3-attention?a=1#stage-lab";
    const out = new URL(applyTrackToUrl(url, "systems"));
    expect(out.pathname).toBe("/llm-learning/learn/m3-attention");
    expect(out.searchParams.get("a")).toBe("1");
    expect(out.searchParams.get("track")).toBe("systems");
    expect(out.hash).toBe("#stage-lab");
  });

  it("replaces an existing track instead of duplicating it", () => {
    const url = "http://localhost/llm-learning/?track=research";
    const out = new URL(applyTrackToUrl(url, "unified"));
    expect(out.searchParams.getAll("track")).toEqual(["unified"]);
  });
});

describe("learning store", () => {
  beforeEach(() => {
    setTrack("unified");
    clearNotation();
    setSrsDue(0);
  });

  it("starts from the documented defaults", () => {
    expect($track.get()).toBe("unified");
    expect($notationInspector.get()).toBeNull();
    expect($srsDue.get()).toBe(0);
  });

  it("switches tracks and ignores invalid values", () => {
    setTrack("research");
    expect($track.get()).toBe("research");
    setTrack("post-training");
    expect($track.get()).toBe("research");
    setTrack("");
    expect($track.get()).toBe("research");
  });

  it("pins and clears the notation inspector", () => {
    pinNotation("d_k");
    expect($notationInspector.get()).toBe("d_k");
    pinNotation("d_model");
    expect($notationInspector.get()).toBe("d_model");
    clearNotation();
    expect($notationInspector.get()).toBeNull();
  });

  it("sanitizes the SRS due count", () => {
    setSrsDue(3.9);
    expect($srsDue.get()).toBe(3);
    setSrsDue(-4);
    expect($srsDue.get()).toBe(0);
    setSrsDue(5);
    setSrsDue(Number.NaN);
    expect($srsDue.get()).toBe(5);
    setSrsDue(Number.POSITIVE_INFINITY);
    expect($srsDue.get()).toBe(5);
  });

  it("notifies subscribers on change", () => {
    const seen: string[] = [];
    const stop = $track.listen((value) => seen.push(value));
    setTrack("systems");
    setTrack("systems");
    stop();
    setTrack("research");
    expect(seen[0]).toBe("systems");
    expect(seen).not.toContain("research");
  });
});
