import { z } from "zod";
import { course } from "../curriculum/course";

const text = (max = 160) =>
  z
    .string()
    .min(1)
    .max(max)
    .refine(
      (v) => v.trim() === v && !/[\p{Cc}\u2014]/u.test(v),
      "空白・制御文字・長いダッシュは使用できません",
    );
const part = "[a-zA-Z0-9_][-a-zA-Z0-9_.]*";
const id = (router = false) =>
  text(256).refine(
    (v) =>
      !v.includes("..") &&
      new RegExp(
        "^" +
          (router ? "~?" : "") +
          part +
          "/" +
          part +
          (router ? "(?::[-a-zA-Z0-9_]+)?" : "") +
          "$",
      ).test(v),
    "owner/name 形式の ID が必要です",
  );
const hf = id(),
  or = id(true);
const count = z.number().int().safe().nonnegative();
const price = z.number().finite().nonnegative().nullable();
const time = z.string().datetime();
const curated = z
  .object({
    key: text(80),
    title: text(),
    summaryJa: text(500),
    lessonIds: z
      .array(text(64))
      .min(1)
      .refine((a) => new Set(a).size === a.length, "教材が重複しています"),
    openRouterId: or.nullish(),
    huggingFaceId: hf.nullish(),
  })
  .strict()
  .refine((v) => v.openRouterId || v.huggingFaceId, "取得元 ID が必要です");
const router = z
  .object({
    modelId: or,
    name: text().nullable(),
    listedAt: time.nullable(),
    contextTokens: count.positive().nullable(),
    pricingUsdPerToken: z.object({ prompt: price, completion: price }).strict(),
    inputModalities: z.array(text(64)),
    outputModalities: z.array(text(64)),
    isOpenWeight: z.boolean().nullable(),
    huggingFaceId: hf.nullable(),
    knowledgeCutoff: z.string().date().nullable(),
  })
  .strict();
const hub = z
  .object({
    modelId: hf,
    rank: count.positive().max(20),
    likes: count.nullable(),
    downloads: count.nullable(),
    trendingScore: z.number().finite().nonnegative().nullable(),
    tags: z.array(text(512)),
    createdAt: time.nullable(),
    libraryName: text().nullable(),
  })
  .strict();

function unique<T>(rows: T[], field: keyof T) {
  const values = rows.map((row) => row[field]).filter((v) => v != null);
  return new Set(values).size === values.length;
}
export const catalogSchema = z
  .object({
    schemaVersion: z.literal(1),
    curated: z
      .array(curated)
      .refine(
        (rows) =>
          unique(rows, "key") &&
          unique(rows, "openRouterId") &&
          unique(rows, "huggingFaceId"),
        "key または取得元 ID が重複しています",
      ),
    snapshot: z
      .object({
        updatedAt: time,
        openRouter: z
          .array(router)
          .min(1)
          .refine((a) => unique(a, "modelId"), "modelId が重複しています"),
        huggingFace: z
          .array(hub)
          .min(1)
          .max(20)
          .refine(
            (a) =>
              unique(a, "modelId") &&
              unique(a, "rank") &&
              a.every((x) => x.rank <= a.length),
            "modelId の重複または順位の不整合",
          ),
      })
      .strict()
      .nullable(),
  })
  .strict();
export type Catalog = z.infer<typeof catalogSchema>;
export type Snapshot = NonNullable<Catalog["snapshot"]>;
export function parseCatalog(
  value: unknown,
  ids?: ReadonlySet<string>,
): Catalog {
  const result = catalogSchema
    .superRefine(({ curated }, ctx) => {
      curated.forEach((row, i) =>
        row.lessonIds.forEach((id, j) => {
          if (!course.some((m) => m.id === id) || (ids && !ids.has(id)))
            ctx.addIssue({
              code: "custom",
              path: ["curated", i, "lessonIds", j],
              message: "未登録の教材 " + id,
            });
        }),
      );
    })
    .safeParse(value);
  if (!result.success)
    throw Error(
      "models/catalog.json\n" +
        result.error.issues
          .map((i) => i.path.join(".") + ": " + i.message)
          .join("\n"),
    );
  return result.data;
}

export function parseCatalogJson(
  raw: string,
  validLessonIds?: ReadonlySet<string>,
): Catalog {
  const value: unknown = JSON.parse(
    raw,
    (key, value: unknown, context?: { source?: string }) => {
      if (
        typeof value === "number" &&
        value === 0 &&
        context?.source &&
        /[1-9]/.test(context.source.split(/e/i)[0]!)
      ) {
        throw Error(
          `数値のアンダーフローを検出しました: ${key} = ${context.source}`,
        );
      }
      return value;
    },
  );
  return parseCatalog(value, validLessonIds);
}
