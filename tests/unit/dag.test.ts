import { describe, expect, it } from "vitest";
import {
  getMissingPrerequisites,
  transitivePrerequisites,
  validateDag,
  type DagNode,
} from "../../src/domain/curriculum/dag";

function node(id: string, ...prerequisites: string[]): DagNode {
  return { id, prerequisites };
}

function errorKinds(nodes: DagNode[]): string[] {
  const out = validateDag(nodes);
  return out.ok ? [] : out.errors.map((e) => e.kind).sort();
}

describe("AC-G-02 DAG validation", () => {
  it("accepts the 1A graph: M3 alone as the root", () => {
    expect(validateDag([node("M3-ATTN")])).toEqual({
      ok: true,
      order: ["M3-ATTN"],
    });
  });

  it("accepts an empty graph", () => {
    expect(validateDag([])).toEqual({ ok: true, order: [] });
  });

  it("orders a diamond with prerequisites first, smallest id first", () => {
    const out = validateDag([
      node("D", "B", "C"),
      node("C", "A"),
      node("B", "A"),
      node("A"),
    ]);
    expect(out).toEqual({ ok: true, order: ["A", "B", "C", "D"] });
  });

  it("breaks ties between ready nodes by lexicographic id", () => {
    const out = validateDag([node("z"), node("m"), node("a", "z")]);
    expect(out).toEqual({ ok: true, order: ["m", "z", "a"] });
  });

  it("rejects a two node cycle", () => {
    const out = validateDag([node("A", "B"), node("B", "A")]);
    expect(out.ok).toBe(false);
    if (!out.ok) {
      const cycle = out.errors.find((e) => e.kind === "cycle");
      expect(cycle?.ids.slice().sort()).toEqual(["A", "B"]);
    }
  });

  it("rejects a long cycle that hides behind a valid prefix", () => {
    const nodes = [
      node("root"),
      node("A", "root", "C"),
      node("B", "A"),
      node("C", "B"),
    ];
    const out = validateDag(nodes);
    expect(out.ok).toBe(false);
    if (!out.ok) {
      const cycle = out.errors.find((e) => e.kind === "cycle");
      expect(cycle?.ids.slice().sort()).toEqual(["A", "B", "C"]);
    }
  });

  it("rejects self references", () => {
    const out = validateDag([node("A", "A")]);
    expect(out.ok).toBe(false);
    if (!out.ok) {
      expect(out.errors.some((e) => e.kind === "self_reference")).toBe(true);
    }
  });

  it("rejects missing references and names the unknown id", () => {
    const out = validateDag([node("A", "ghost")]);
    expect(out.ok).toBe(false);
    if (!out.ok) {
      const missing = out.errors.find((e) => e.kind === "missing_reference");
      expect(missing?.ids).toEqual(["ghost"]);
    }
  });

  it("rejects duplicate ids", () => {
    expect(errorKinds([node("A"), node("A")])).toContain("duplicate_id");
  });

  it("never throws on hostile input", () => {
    const hostile: DagNode[][] = [
      [node("A", "A", "A")],
      [node("", "")],
      [node("A", "B"), node("B", "C"), node("C", "A"), node("C", "A")],
    ];
    for (const nodes of hostile) {
      expect(() => validateDag(nodes)).not.toThrow();
      expect(validateDag(nodes).ok).toBe(false);
    }
  });
});

describe("advisory prerequisites (locked never blocks)", () => {
  const nodes = [node("A"), node("B", "A"), node("C", "A", "B")];

  it("lists direct prerequisites that are not passed yet, in definition order", () => {
    expect(getMissingPrerequisites(nodes, "C", [])).toEqual(["A", "B"]);
    expect(getMissingPrerequisites(nodes, "C", ["A"])).toEqual(["B"]);
    expect(getMissingPrerequisites(nodes, "C", new Set(["A", "B"]))).toEqual([]);
  });

  it("returns nothing for roots and unknown ids", () => {
    expect(getMissingPrerequisites(nodes, "A", [])).toEqual([]);
    expect(getMissingPrerequisites(nodes, "zzz", [])).toEqual([]);
  });

  it("computes transitive prerequisites in lexical order", () => {
    expect(transitivePrerequisites(nodes, "C")).toEqual(["A", "B"]);
    expect(transitivePrerequisites(nodes, "B")).toEqual(["A"]);
    expect(transitivePrerequisites(nodes, "A")).toEqual([]);
  });

  it("terminates on cyclic input", () => {
    const cyclic = [node("A", "B"), node("B", "A")];
    expect(() => transitivePrerequisites(cyclic, "A")).not.toThrow();
  });
});
