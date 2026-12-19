export interface DagNode {
  id: string;
  prerequisites: readonly string[];
}
export type DagError = {
  kind: "cycle" | "missing_reference" | "duplicate_id" | "self_reference";
  ids: string[];
};
export type DagResult =
  { ok: true; order: string[] } | { ok: false; errors: DagError[] };

type Nodes = readonly DagNode[];
export function getMissingPrerequisites(
  nodes: Nodes,
  id: string,
  passedIds: Iterable<string>,
) {
  const done = new Set(passedIds);
  return (
    nodes.find((n) => n.id === id)?.prerequisites.filter((k) => !done.has(k)) ??
    []
  );
}
export function transitivePrerequisites(nodes: Nodes, id: string) {
  const map = new Map(nodes.map((n) => [n.id, n.prerequisites])),
    seen = new Set([id]);
  for (const key of seen) for (const p of map.get(key) ?? []) seen.add(p);
  seen.delete(id);
  return [...seen].sort();
}
export function validateDag(nodes: Nodes): DagResult {
  const pending = new Map<string, Set<string>>(),
    errors: DagError[] = [],
    order: string[] = [];
  for (const { id, prerequisites } of nodes) {
    if (pending.has(id)) errors.push({ kind: "duplicate_id", ids: [id] });
    if (prerequisites.includes(id))
      errors.push({ kind: "self_reference", ids: [id] });
    pending.set(id, new Set(prerequisites));
  }
  const missing = [
    ...new Set(
      nodes.flatMap((n) => n.prerequisites).filter((id) => !pending.has(id)),
    ),
  ];
  if (missing.length) errors.push({ kind: "missing_reference", ids: missing });
  if (errors.length) return { ok: false, errors };
  while (pending.size) {
    const id = [...pending.keys()]
      .filter((k) => !pending.get(k)!.size)
      .sort()[0];
    if (id === undefined) {
      const ids = [...pending.keys()].filter((k) =>
        transitivePrerequisites(nodes, k).some((p) => pending.get(p)?.has(k)),
      );
      return { ok: false, errors: [{ kind: "cycle", ids }] };
    }
    pending.delete(id);
    order.push(id);
    for (const deps of pending.values()) deps.delete(id);
  }
  return { ok: true, order };
}
