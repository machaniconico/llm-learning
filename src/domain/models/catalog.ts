import type { Catalog, Snapshot } from "./schema";
import { matchesGlossary } from "../curriculum/glossary-search";

type Router = Snapshot["openRouter"][number];
type Hub = Snapshot["huggingFace"][number];
export type Model = {
  key: string;
  title: string;
  id: string;
  hfId?: string | null;
  note?: string;
  lessonIds: string[];
  router?: Router;
  hub?: Hub;
};
export const byId = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
export function assemble({ curated, snapshot }: Catalog) {
  const routers = new Map(snapshot?.openRouter.map((r) => [r.modelId, r]));
  const hubs = new Map(snapshot?.huggingFace.map((h) => [h.modelId, h]));
  const used = new Set<string>();
  function row(
    key: string,
    id: string,
    edit?: Catalog["curated"][number],
  ): Model {
    const router = edit && !edit.openRouterId ? undefined : routers.get(id);
    if (router) routers.delete(id);
    const hfId = edit?.huggingFaceId ?? router?.huggingFaceId;
    const hub = hfId ? hubs.get(hfId) : undefined;
    if (hub) used.add(hub.modelId);
    return {
      key,
      id,
      hfId,
      title: edit?.title ?? router?.name ?? id,
      note: edit?.summaryJa,
      lessonIds: edit?.lessonIds ?? [],
      router,
      hub,
    };
  }
  const first = curated.map((c) =>
    row("curated:" + c.key, c.openRouterId ?? c.huggingFaceId!, c),
  );
  const rest = Array.from(routers.keys(), (id) => row("openrouter:" + id, id));
  for (const [id, hub] of hubs)
    if (!used.has(id))
      rest.push({
        key: "huggingface:" + id,
        id,
        title: id,
        lessonIds: [],
        hub,
      });
  const date = (m: Model) =>
    Date.parse(m.router?.listedAt ?? m.hub?.createdAt ?? "") || 0;
  return first.concat(
    rest.sort((a, b) => date(b) - date(a) || byId(a.id, b.id)),
  );
}
export const defaults = { query: "", source: "", weight: "", sort: "" };
export function filterModels(
  models: Model[],
  { query, source, weight, sort }: typeof defaults,
) {
  const rows = models.filter(
    (m) =>
      (!source || (source === "router" ? m.router : m.hub)) &&
      (!weight || String(m.router?.isOpenWeight ?? null) === weight) &&
      matchesGlossary(
        [
          m.id,
          m.title,
          m.router?.name,
          m.hfId,
          m.note,
          ...(m.hub?.tags ?? []),
        ].join(" "),
        query,
      ),
  );
  if (sort === "context")
    rows.sort(
      (a, b) => (b.router?.contextTokens ?? 0) - (a.router?.contextTokens ?? 0),
    );
  if (sort === "price")
    rows.sort(
      (a, b) =>
        (a.router?.pricingUsdPerToken.prompt ?? Infinity) -
        (b.router?.pricingUsdPerToken.prompt ?? Infinity),
    );
  return rows;
}
export function unitPrice(n?: number | null) {
  if (n == null) return "未取得";
  return (n * 1e6).toLocaleString("en-US", { maximumSignificantDigits: 12 });
}
