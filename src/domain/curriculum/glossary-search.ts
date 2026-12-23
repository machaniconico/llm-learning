type GlossaryItem = {
  id?: string;
  ja?: string;
  en?: string;
  alias?: string;
  name?: string;
  nameEn?: string;
  latex?: string;
  shape?: string;
  definition?: string;
};

export function normalizeQuery(query: string): string {
  return query.normalize("NFKC").toLowerCase().trim().replace(/\s+/gu, " ");
}

export function glossarySearchText(item: GlossaryItem): string {
  return [
    item.id,
    item.ja,
    item.en,
    item.alias,
    item.name,
    item.nameEn,
    item.latex,
    item.shape,
    item.definition,
  ].join(" ");
}

export function matchesGlossary(
  item: GlossaryItem | string,
  query: string,
): boolean {
  const words = normalizeQuery(query);
  if (!words) return true;

  const text = normalizeQuery(
    typeof item === "string" ? item : glossarySearchText(item),
  );
  return words.split(" ").every((word) => text.includes(word));
}
