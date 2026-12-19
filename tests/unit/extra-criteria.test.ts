// 追補 2 (X2, X4, X6) の追加検査。契約は .omc/r3-1a/x-contracts.md。
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import "fake-indexeddb/auto";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { z } from "zod";
import {
  DAY_MS,
  applyDelayedTest,
  applyLadder,
  evaluateLadder,
  type LadderEvidence,
  type MasteryRecord,
} from "../../src/domain/progress/mastery-fsm";
import { exportAllData, importAllData } from "../../src/persistence/backup";
import { LearningDatabase } from "../../src/persistence/database";
import { matrixFromRows, matrixToRows, matmul, transpose } from "../../src/numerics/matrix";
import { softmax } from "../../src/numerics/softmax";
import { scaledDotProductAttention } from "../../src/numerics/attention";
import { applyRope } from "../../src/numerics/rope";
import {
  attentionScoreMatrixBytes,
  attentionWeightParams,
  kvCacheBytes,
  type AttentionCostConfig,
} from "../../src/numerics/cost-models";

const must = <T>(v: T | undefined): T => {
  if (v === undefined) throw new Error("unexpected undefined");
  return v;
};

// ---------------------------------------------------------------- X2
const INCOMPLETE: LadderEvidence = {
  deriveCompleted: false,
  implementPassRate: 0.5,
  debugCorrectCount: 1,
  debugTotalCount: 3,
  estimatePassed: false,
  defendWritten: false,
  quizScore: 0.9,
};
const COMPLETE: LadderEvidence = {
  deriveCompleted: true,
  implementPassRate: 1,
  debugCorrectCount: 3,
  debugTotalCount: 3,
  estimatePassed: true,
  defendWritten: true,
  quizScore: 0.8,
};

describe("X2 FSM: locked/available/in_progress は遅延テストの対象外", () => {
  const starts: MasteryRecord[] = [
    { state: "locked", enteredAtMs: null },
    { state: "available", enteredAtMs: null },
    { state: "in_progress", enteredAtMs: null },
    { state: "in_progress", enteredAtMs: 0 }, // Import 由来の不整合な時刻
  ];
  for (const start of starts) {
    for (const passed of [true, false]) {
      for (const days of [7, 30, 365]) {
        for (const delta of [-1, 0, 1]) {
          it(`${start.state}/${String(start.enteredAtMs)} passed=${passed} ${days}d${delta >= 0 ? "+" : ""}${delta}ms`, () => {
            const frozen = Object.freeze({ ...start });
            const r = applyDelayedTest(frozen, { passed }, days * DAY_MS + delta);
            expect(r.outcome).toBe("not_applicable");
            expect(r.record).toEqual(start);
          });
        }
      }
    }
  }

  it("クイズ 80% 以上でもラダー未完了なら passed へ進まない", () => {
    const verdict = evaluateLadder(INCOMPLETE);
    expect(verdict.passed).toBe(false);
    expect(verdict.missing).not.toContain("quiz");
    expect(verdict.missing.length).toBeGreaterThanOrEqual(4);
    for (const start of starts.slice(0, 3)) {
      const after = applyLadder(start, INCOMPLETE, 5 * DAY_MS);
      expect(after).toEqual({ state: "in_progress", enteredAtMs: null });
      expect(applyDelayedTest(after, { passed: true }, 90 * DAY_MS).outcome).toBe("not_applicable");
    }
  });
});

describe("X2 Import 経由でも passed 以上に進まない", () => {
  let seq = 0;
  type Doc = { schemaVersion: number; tables: Record<string, unknown[]> };
  const row = (state: string, ladder: LadderEvidence) => ({
    moduleId: "M3-ATTN",
    state,
    enteredAtMs: state === "in_progress" ? null : 1_000,
    ladder,
    updatedAtMs: 2_000,
  });
  async function docWith(db: LearningDatabase, rows: unknown[]): Promise<string> {
    const doc = JSON.parse(await exportAllData(db)) as Doc;
    doc.tables["moduleProgress"] = rows;
    return JSON.stringify(doc);
  }
  const freshDb = () => new LearningDatabase(`x2-${process.pid}-${++seq}`);

  it("ラダー未完了 + クイズ 90% の in_progress は受理され、状態は in_progress のまま", async () => {
    const db = freshDb();
    const res = await importAllData(db, await docWith(db, [row("in_progress", INCOMPLETE)]));
    expect(res.ok).toBe(true);
    const stored = (await db.table("moduleProgress").toArray()) as ReturnType<typeof row>[];
    expect(stored.map((r) => r.state)).toEqual(["in_progress"]);
    const rec: MasteryRecord = { state: "in_progress", enteredAtMs: null };
    expect(applyLadder(rec, must(stored[0]).ladder, 9e12).state).toBe("in_progress");
  });

  for (const state of ["passed", "retained", "mastered"]) {
    it(`ラダー未完了の ${state} 行は schema_mismatch で拒否し、既存データは無変更`, async () => {
      const db = freshDb();
      const seeded = await importAllData(db, await docWith(db, [row("in_progress", INCOMPLETE)]));
      expect(seeded.ok).toBe(true);
      const before = await exportAllData(db);
      const res = await importAllData(db, await docWith(db, [row(state, INCOMPLETE)]));
      expect(res).toMatchObject({ ok: false, error: "schema_mismatch" });
      expect(await exportAllData(db)).toBe(before);
    });
  }

  it("対照: ラダー完了の passed 行は受理される", async () => {
    const db = freshDb();
    const res = await importAllData(db, await docWith(db, [row("passed", COMPLETE)]));
    expect(res.ok).toBe(true);
  });
});

// ------------------------------------------------- 一時コピー上の validate-content (X4, X6)
const ROOT = process.cwd();
const MDX_REL = path.join("src", "content", "modules", "m3-attention.mdx");
const FIG_REL = path.join("src", "content", "figures", "generated.json");
const sha = (p: string) => createHash("sha256").update(readFileSync(p)).digest("hex");
const realHashes = { mdx: sha(path.join(ROOT, MDX_REL)), fig: sha(path.join(ROOT, FIG_REL)) };
let tmp = "";

function validate(): { status: number | null; stderr: string } {
  const bin = path.join(ROOT, "node_modules", ".bin", "tsx");
  const r = spawnSync(bin, ["scripts/validate-content.ts", "--root", tmp], {
    cwd: ROOT,
    encoding: "utf8",
    timeout: 120_000,
  });
  return { status: r.status, stderr: r.stderr };
}
function withMdx<T>(mutate: (src: string) => string, run: () => T): T {
  const file = path.join(tmp, MDX_REL);
  const original = readFileSync(file, "utf8");
  writeFileSync(file, mutate(original));
  try {
    return run();
  } finally {
    writeFileSync(file, original);
  }
}
const failed = (r: { status: number | null }) => typeof r.status === "number" && r.status !== 0;

beforeAll(() => {
  tmp = mkdtempSync(path.join(os.tmpdir(), "x-criteria-"));
  expect(path.relative(ROOT, tmp).startsWith("..")).toBe(true);
  cpSync(path.join(ROOT, "src", "content"), path.join(tmp, "src", "content"), { recursive: true });
  cpSync(path.join(ROOT, "public"), path.join(tmp, "public"), { recursive: true });
});
afterAll(() => {
  if (tmp) rmSync(tmp, { recursive: true, force: true });
});

describe("X4 図の参照は BASE_URL 経由のみ(一時コピー上で破壊)", () => {
  const fig = z
    .object({ figures: z.array(z.object({ id: z.string(), file: z.string(), alt: z.string() })).min(1) })
    .parse(JSON.parse(readFileSync(path.join(ROOT, FIG_REL), "utf8")))
    .figures[0];
  const f = must(fig);
  const block = (src: string) =>
    `\n\n<figure data-figure-id="${f.id}"><img src="${src}" alt="${f.alt}" /><figcaption>補足</figcaption><span data-figure-label>ラベル</span></figure>\n`;

  it("対照: 無改変と無害な追記は exit 0", () => {
    expect(validate().status).toBe(0);
    expect(withMdx((s) => `${s}\n\n補足の段落です。\n`, validate).status).toBe(0);
  });

  const bad: [string, string][] = [
    ["ルート絶対", block(`/${f.file}`)],
    ["base 付きハードコード", block(`/llm-learning/${f.file}`)],
    ["相対パス", block(f.file)],
    ["絶対 URL", block(`https://machaniconico.github.io/llm-learning/${f.file}`)],
    ["Markdown 画像", `\n\n![${f.alt}](/${f.file})\n`],
  ];
  for (const [name, addition] of bad) {
    it(`${name}は非 0 で、BASE_URL に言及し、元に戻すと 0`, () => {
      const r = withMdx((s) => s + addition, validate);
      expect(failed(r), r.stderr).toBe(true);
      expect(r.stderr).toContain("BASE_URL");
      expect(validate().status).toBe(0);
    });
  }
});

// ---------------------------------------------------------------- X6
const V = z.array(z.number());
const M = z.array(z.array(z.number()));
type Obj = Record<string, unknown>;

function compute(kind: string, i: Obj): Obj {
  const n = (k: string) => z.number().parse(i[k]);
  const v = (k: string) => V.parse(i[k]);
  const m = (k: string) => matrixFromRows(M.parse(i[k]));
  const cfg = () => i["config"] as AttentionCostConfig;
  switch (kind) {
    case "dot-product":
      return { score: must(matmul(matrixFromRows([v("q")]), transpose(matrixFromRows([v("k")]))).data[0]) };
    case "scale":
      return { scaled: n("score") / Math.sqrt(n("dK")) };
    case "dot-variance":
      return { variance: n("dK"), scaledVariance: n("dK") / Math.sqrt(n("dK")) ** 2 };
    case "softmax":
      return { weights: Array.from(softmax(v("scores"))) };
    case "attention": {
      const r = scaledDotProductAttention(m("q"), m("k"), m("v"), { causal: i["causal"] === true });
      return { weights: matrixToRows(r.weights), output: matrixToRows(r.output) };
    }
    case "matmul":
      return { product: matrixToRows(matmul(m("a"), m("b"))) };
    case "rope": {
      const p = n("pairIndex");
      const x = v("x");
      const row = Array.from({ length: n("headDim") }, () => 0);
      row[2 * p] = must(x[0]);
      row[2 * p + 1] = must(x[1]);
      const base = i["base"] === undefined ? undefined : n("base");
      const out = must(matrixToRows(applyRope(matrixFromRows([row]), [n("m")], base))[0]);
      return { rotated: [must(out[2 * p]), must(out[2 * p + 1])] };
    }
    case "score-matrix-bytes":
      return {
        bytes: attentionScoreMatrixBytes({
          batch: n("batch"),
          heads: n("heads"),
          seqLen: n("seqLen"),
          bytesPerElement: n("bytesPerElement"),
        }),
      };
    case "kv-cache-bytes":
      return { bytes: kvCacheBytes(cfg(), { batch: n("batch"), seqLen: n("seqLen") }) };
    case "weight-params":
      return { params: attentionWeightParams(cfg()) };
    default:
      throw new Error(`未定義の kind: ${kind}`);
  }
}
const flat = (x: unknown): number[] =>
  typeof x === "number"
    ? [x]
    : Array.isArray(x)
      ? x.flatMap(flat)
      : x && typeof x === "object"
        ? Object.values(x).flatMap(flat)
        : [];
const close = (a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));

describe("X6 数式のやさしい説明", () => {
  const source = readFileSync(path.join(ROOT, MDX_REL), "utf8");
  const tags = [...source.matchAll(/<MathExplain\b([\s\S]*?)\/?>/g)].map((t) => {
    const attrs: Record<string, string> = {};
    for (const a of (t[1] ?? "").matchAll(/(\w+)='([^']*)'/g)) attrs[must(a[1])] = must(a[2]);
    return attrs;
  });

  it("手計算の閉形式と numerics が一致する(attention の検算)", () => {
    const s = 1 / Math.sqrt(2);
    const w0 = 1 / (1 + Math.exp(-s));
    const inputs = { q: [[1, 0]], k: [[1, 0], [0, 1]], v: [[10], [20]] };
    const out = compute("attention", inputs);
    expect(close(must(flat(out["output"])[0]), 10 * w0 + 20 * (1 - w0))).toBe(true);
    expect(flat(out["weights"]).map((x, idx) => close(x, [w0, 1 - w0][idx] ?? NaN))).toEqual([true, true]);
  });

  it("MathExplain の数は display 数式 ($$...$$) の数と一致し、1 件以上ある", () => {
    const displays = (source.match(/\$\$[\s\S]*?\$\$/g) ?? []).length;
    expect(displays).toBeGreaterThanOrEqual(3);
    expect(tags.length).toBe(displays);
  });

  it("全例の result が numerics の再計算と 1e-9 以内で一致し、入力は小さな数", () => {
    const problems: string[] = [];
    tags.forEach((t, idx) => {
      const label = `#${idx + 1} ${t["kind"] ?? "?"}`;
      try {
        const inputs = JSON.parse(must(t["inputs"])) as Obj;
        const stored = JSON.parse(must(t["result"])) as Obj;
        const expected = compute(must(t["kind"]), inputs);
        expect(Object.keys(stored).sort()).toEqual(Object.keys(expected).sort());
        for (const key of Object.keys(expected)) {
          const a = flat(stored[key]);
          const b = flat(expected[key]);
          if (a.length !== b.length || !a.every((x, j) => close(x, must(b[j])))) problems.push(`${label}: ${key} 不一致`);
        }
        for (const x of flat(inputs)) {
          if (Math.abs(x) > 1e4 || Number(x.toPrecision(4)) !== x) problems.push(`${label}: 入力 ${x} は小さな数でない`);
        }
      } catch (e) {
        problems.push(`${label}: ${(e as Error).message}`);
      }
    });
    expect(problems).toEqual([]);
  });

  it("validate-content: 説明なしの display 数式と result の改ざんを検出し、戻すと 0", () => {
    const missing = withMdx((s) => `${s}\n\n$$\nz = x + y\n$$\n`, validate);
    expect(failed(missing), missing.stderr).toBe(true);
    expect(missing.stderr).toMatch(/math/i);

    const tampered = withMdx(
      (s) =>
        s.replace(/result='([^']*)'/, (_all, json: string) => {
          let bumped = false;
          const next = JSON.stringify(
            JSON.parse(json),
            (_k, val: unknown) => (typeof val === "number" && !bumped ? ((bumped = true), val * 1.01 + 0.01) : val),
          );
          return `result='${next}'`;
        }),
      validate,
    );
    expect(failed(tampered), tampered.stderr).toBe(true);
    expect(tampered.stderr).toMatch(/math/i);
    expect(validate().status).toBe(0);
  });
});

it("実ツリーは書き換えられていない", () => {
  expect(sha(path.join(ROOT, MDX_REL))).toBe(realHashes.mdx);
  expect(sha(path.join(ROOT, FIG_REL))).toBe(realHashes.fig);
});
