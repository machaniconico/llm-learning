import { DIAGNOSTIC_MODULE_ORDER } from "./diagnostic-router";
const rows = [
  ["m1-autograd", "自動微分", 0, [3], "Autograd"],
  ["m2-bpe", "語彙の作り方", 0, [3], "Byte-level BPE"],
  ["m3-attention", "Attention", 1, [], "Attention"],
  ["m4-transformer-gpt", "GPT の構造", 2, [1, 2], "Transformer"],
  ["m5-training-bugzoo", "学習と診断", 2, [4], "Bug Zoo"],
  ["m6-sampling-kvcache", "生成と記憶", 3, [4], "Sampling"],
  ["m7-scaling-estimation", "規模と予算", 4, [5, 6], "Scaling"],
  ["m8-eval-statistics", "評価の統計", 4, [5], "Statistics"],
] as const;
export const course = DIAGNOSTIC_MODULE_ORDER.map((id, i) => {
  const [slug, title, phase, parents, en] = rows[i]!;
  return {
    id,
    slug,
    title,
    phase,
    en,
    number: i + 1,
    prerequisites: parents.map((n) => DIAGNOSTIC_MODULE_ORDER[n - 1]!),
  };
});
export function fromSlug(slug: string) {
  const entry = course.find((m) => m.slug === slug);
  if (!entry) throw Error("未登録の教材 " + slug);
  return entry;
}
