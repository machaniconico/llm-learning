import {
  openSync,
  closeSync,
  readFileSync,
  writeFileSync,
  renameSync,
  unlinkSync,
} from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { setTimeout as delay } from "node:timers/promises";
import { z } from "zod";
import { parseCatalog, parseCatalogJson } from "../src/domain/models/schema";
import { assemble, byId } from "../src/domain/models/catalog";

const api = z.object({
  openRouter: z
    .object({
      data: z
        .array(
          z.object({
            id: z.string(),
            name: z.string().nullish(),
            created: z.number().int().nullish(),
            context_length: z.number().nullish(),
            pricing: z
              .object({ prompt: z.unknown(), completion: z.unknown() })
              .nullish(),
            architecture: z
              .object({
                input_modalities: z.array(z.string()).nullish(),
                output_modalities: z.array(z.string()).nullish(),
              })
              .nullish(),
            is_open_weight: z.boolean().nullish(),
            hugging_face_id: z.string().nullish(),
            knowledge_cutoff: z.string().nullish(),
          }),
        )
        .min(1),
      links: z.object({ next: z.null().optional() }).nullish(),
      next: z.null().optional(),
      next_cursor: z.null().optional(),
      has_more: z.literal(false).optional(),
      total_count: z.number().optional(),
    })
    .refine(
      (r) => r.total_count == null || r.total_count === r.data.length,
      "OpenRouter の取得が不完全です",
    ),
  huggingFace: z
    .array(
      z.object({
        id: z.string(),
        likes: z.number().nullish(),
        downloads: z.number().nullish(),
        trendingScore: z.number().nullish(),
        tags: z.array(z.string()).nullish(),
        createdAt: z.string().datetime({ offset: true }).nullish(),
        library_name: z.string().nullish(),
      }),
    )
    .min(1)
    .max(20),
});
function parseSource(text: string): unknown {
  return JSON.parse(
    text,
    (key, value: unknown, context?: { source?: string }) => {
      // Preserve the mantissa for price() before a tiny literal is mistaken for free.
      if ((key === "prompt" || key === "completion") && value === 0)
        return context?.source ?? value;
      return value;
    },
  );
}
function price(value: unknown, id: string) {
  if (value == null || value === "-1" || value === -1) return null;
  const s = String(value).trim();
  const n = Number(s);
  if (
    (typeof value === "string" || typeof value === "number") &&
    /^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(s) &&
    Number.isFinite(n) &&
    (n > 0 || !/[1-9]/.test(s.split(/e/i)[0]!))
  )
    return n;
  console.warn(id, "不正な単価を未取得にしました", value);
  return null;
}
type Entry = { modelId: string };
const order = (a: Entry, b: Entry) => byId(a.modelId, b.modelId);
export function normalize(raw: unknown) {
  const { openRouter, huggingFace } = api.parse(raw);
  return {
    updatedAt: new Date().toISOString(),
    openRouter: openRouter.data
      .map((m) => ({
        modelId: m.id,
        name: m.name?.trim().replaceAll("\u2014", "-") ?? null,
        listedAt:
          m.created == null ? null : new Date(m.created * 1000).toISOString(),
        contextTokens: m.context_length ?? null,
        pricingUsdPerToken: {
          prompt: price(m.pricing?.prompt, m.id),
          completion: price(m.pricing?.completion, m.id),
        },
        inputModalities: m.architecture?.input_modalities ?? [],
        outputModalities: m.architecture?.output_modalities ?? [],
        isOpenWeight: m.is_open_weight ?? null,
        huggingFaceId: m.hugging_face_id || null,
        knowledgeCutoff: m.knowledge_cutoff ?? null,
      }))
      .sort(order),
    huggingFace: huggingFace
      .map((m, i) => ({
        modelId: m.id,
        rank: i + 1,
        likes: m.likes ?? null,
        downloads: m.downloads ?? null,
        trendingScore: m.trendingScore ?? null,
        tags: m.tags ?? [],
        createdAt: m.createdAt ? new Date(m.createdAt).toISOString() : null,
        libraryName: m.library_name ?? null,
      }))
      .sort(order),
  };
}
const routerUrl = "https://openrouter.ai/api/v1/models";
function hasNextLink(link: string) {
  // Skip URI references and quoted parameter values that may contain "; rel=".
  const parts =
    /<[^>]*>|"(?:[^"\\]|\\.)*"|;\s*rel\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^",;\s]+))/gi;
  for (const match of link.matchAll(parts)) {
    const rel = match[1]?.replace(/\\(.)/g, "$1") ?? match[2];
    if (rel?.toLowerCase().split(/\s+/).includes("next")) return true;
  }
  return false;
}
async function request(url: string, retry = true): Promise<unknown> {
  let response: Response;
  let body: string | undefined;
  try {
    response = await fetch(url, { signal: AbortSignal.timeout(10000) });
    if (response.ok) body = await response.text();
  } catch (error) {
    if (!retry || error instanceof SyntaxError) throw error;
    await delay(300);
    return request(url, false);
  }
  if (body !== undefined) {
    if (url === routerUrl && hasNextLink(response.headers.get("link") ?? ""))
      throw Error("OpenRouter の取得が不完全です（Link rel=next）");
    return parseSource(body);
  }
  const header = response.headers.get("retry-after");
  const wait =
    header == null
      ? 500
      : /^\d+$/.test(header)
        ? Number(header) * 1000
        : Math.max(0, Date.parse(header) - Date.now());
  if (
    retry &&
    (response.status === 429 || response.status >= 500) &&
    wait <= 10000
  ) {
    await delay(wait);
    return request(url, false);
  }
  throw Error(url + " HTTP " + response.status + " Retry-After " + header);
}
function report(source: string, old: Entry[], next: Entry[]) {
  const before = new Map(old.map((m) => [m.modelId, JSON.stringify(m)]));
  let added = 0,
    changed = 0;
  for (const row of next) {
    if (!before.has(row.modelId)) added++;
    else if (before.get(row.modelId) !== JSON.stringify(row)) changed++;
    before.delete(row.modelId);
  }
  console.log(source, "追加", added, "更新", changed, "削除", before.size);
}
export async function update(args: string[]) {
  const { values, tokens } = parseArgs({
    args,
    tokens: true,
    options: {
      root: { type: "string" },
      fixture: { type: "string" },
      "dry-run": { type: "boolean" },
    },
  });
  if (
    tokens.length !== Object.keys(values).length ||
    values.root === "" ||
    values.fixture === ""
  )
    throw Error("フラグの重複または空の引数");
  const file = resolve(values.root ?? ".", "src/content/models/catalog.json");
  const original = readFileSync(file, "utf8");
  const catalog = parseCatalogJson(original);
  const raw = values.fixture
    ? parseSource(readFileSync(values.fixture, "utf8"))
    : {
        openRouter: await request(routerUrl),
        huggingFace: await request(
          "https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore&direction=-1&limit=20",
        ),
      };
  const next = parseCatalog({ ...catalog, snapshot: normalize(raw) });
  const snapshot = next.snapshot!;
  const rows = assemble(next);
  for (const source of ["openRouter", "huggingFace"] as const)
    report(source, catalog.snapshot?.[source] ?? [], snapshot[source]);
  const changed =
    JSON.stringify({ ...snapshot, updatedAt: catalog.snapshot?.updatedAt }) !==
    JSON.stringify(catalog.snapshot);
  console.log(
    "一覧",
    rows.length,
    changed ? "保存予定" : "変更なし",
    values["dry-run"] ? "(dry-run)" : "",
  );
  if (!changed || values["dry-run"]) return;
  const tmp = file + "." + process.pid + ".tmp";
  const fd = openSync(tmp, "wx");
  try {
    try {
      writeFileSync(fd, JSON.stringify(next, null, 2) + "\n");
    } finally {
      closeSync(fd);
    }
    if (readFileSync(file, "utf8") !== original)
      throw Error("取得中にカタログが変更されました");
    renameSync(tmp, file);
  } catch (error) {
    unlinkSync(tmp);
    throw error;
  }
}
if (import.meta.main)
  update(process.argv.slice(2)).catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
