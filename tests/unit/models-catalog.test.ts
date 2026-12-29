import { it, expect } from "vitest";
import { mkdtempSync, cpSync, writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { spawnSync } from "node:child_process";
import { normalize } from "../../scripts/update-models";
import { parseCatalog, parseCatalogJson } from "../../src/domain/models/schema";
import {
  assemble,
  filterModels,
  defaults,
  unitPrice,
} from "../../src/domain/models/catalog";
import fixture from "../fixtures/models-api.json";
import { copyContentTree } from "../helpers/content-tree";
const edit = {
  key: "a",
  title: "教材",
  summaryJa: "コスト",
  lessonIds: ["M3-ATTN"],
  openRouterId: "lab/base",
};
const input = {
  schemaVersion: 1,
  curated: [edit],
  snapshot: normalize(fixture),
};
it("rejects invalid nested values and missing tree lessons", () => {
  for (const patch of [
    { key: " " },
    { title: "a\u2014b" },
    { summaryJa: "a\nb" },
    { lessonIds: [] },
    { lessonIds: ["M3-ATTN", "M3-ATTN"] },
    { openRouterId: null },
    { openRouterId: "https://lab/base" },
    { openRouterId: "../base" },
  ])
    expect(() =>
      parseCatalog({ ...input, curated: [{ ...edit, ...patch }] }),
    ).toThrow();
  for (const patch of [
    { contextTokens: 0 },
    { listedAt: "2026-02-30T00:00:00Z" },
    { extra: true },
    { modelId: "lab/other" },
  ]) {
    const value = structuredClone(input);
    Object.assign(value.snapshot.openRouter[0]!, patch);
    expect(() => parseCatalog(value)).toThrow();
  }
  expect(() => parseCatalog({ ...input, schemaVersion: 2 })).toThrow();
  expect(() => parseCatalog(input, new Set())).toThrow(/lessonIds/);
});
it("matches exact IDs, keeps variants, handles stale notes and sorts missing values last", () => {
  const rows = assemble(parseCatalog(input));
  expect(rows).toHaveLength(4);
  expect(rows[0]?.hub?.downloads).toBe(42);
  expect(rows[0]?.router?.name).toBe("Base-LLM");
  expect(
    filterModels(rows, {
      ...defaults,
      query: "ＢＡＳＥ　コスト",
      weight: "true",
      source: "hub",
    }),
  ).toEqual([rows[0]]);
  expect(filterModels(rows, { ...defaults, query: "chat" })[0]?.id).toBe(
    "Lab/Trend",
  );
  expect(filterModels(rows, { ...defaults, sort: "context" })[0]).toBe(rows[0]);
  const sorted = filterModels(rows, { ...defaults, sort: "price" });
  expect(sorted[0]?.id).toBe("lab/base:free");
  expect(
    sorted.map((m) => unitPrice(m.router?.pricingUsdPerToken.prompt)),
  ).toEqual(["0", "0.000000001", "未取得", "未取得"]);
  expect(sorted[0]?.router?.pricingUsdPerToken.completion).toBeNull();
  expect(assemble(parseCatalog({ ...input, snapshot: null }))[0]?.note).toBe(
    edit.summaryJa,
  );
  expect(
    assemble(
      parseCatalog({
        ...input,
        curated: [{ ...edit, huggingFaceId: "Lab/Trend" }],
      }),
    )[0]?.hub?.rank,
  ).toBe(1);
});
it("reports the catalog and field from --root", () => {
  const root = mkdtempSync(join(tmpdir(), "invalid-catalog-"));
  try {
    cpSync("src/content", join(root, "src/content"), { recursive: true });
    writeFileSync(
      join(root, "src/content/models/catalog.json"),
      JSON.stringify({
        ...input,
        curated: [{ ...edit, lessonIds: ["missing"] }],
      }),
    );
    const result = spawnSync(
      process.execPath,
      ["--import", "tsx", "scripts/validate-content.ts", "--root", root],
      { encoding: "utf8" },
    );
    expect(result.status).toBe(1);
    expect(result.stderr).toMatch(
      /models\/catalog.json[\s\S]*curated.0.lessonIds.0/,
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

it("rejects a saved price that underflows to zero in the parser and validator", () => {
  const zero = JSON.stringify(input);
  const raw = zero.replace('"prompt":0,', '"prompt":1e-999,');
  expect(raw).toContain('"prompt":1e-999');
  expect(JSON.parse(raw)).toEqual(input);
  const temp = mkdtempSync(join(tmpdir(), "underflow-catalog-"));
  try {
    const root = copyContentTree(temp);
    writeFileSync(join(root, "src/content/models/catalog.json"), raw);
    const result = spawnSync(
      process.execPath,
      ["--import", "tsx", "scripts/validate-content.ts", "--root", root],
      { encoding: "utf8" },
    );
    const underflow = /数値のアンダーフローを検出しました: .*1e-999/;
    expect(result.status).toBe(1);
    expect(result.stderr).toContain("models/catalog.json");
    expect(result.stderr).toMatch(underflow);
    expect(() => parseCatalogJson(raw)).toThrow(underflow);
    expect(parseCatalogJson(zero)).toEqual(input);
    expect(
      parseCatalogJson(zero.replace('"prompt":0,', '"prompt":0.0,')),
    ).toEqual(input);
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
});
