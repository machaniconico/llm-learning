// AC-G-07 の境界 (X4 BASE_URL, X6 math)。M3 の一時コピーへ 1 件ずつ追記して validate-content を実行する。
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  runValidator,
  withContentTree,
  type ScriptRun,
} from "../helpers/content-tree";

const M3_REL = ["src", "content", "modules", "m3-attention.mdx"] as const;
const TIMEOUT = 400_000;

interface Probe {
  during: ScriptRun;
  after: ScriptRun;
}

/** M3 の一時コピーに追記して検証し、元へ戻して再検証する。実際に書き換わったことも確認する。 */
function probe(addition: string): Promise<Probe> {
  return withContentTree(async (root) => {
    const file = path.join(root, ...M3_REL);
    const original = readFileSync(file, "utf8");
    writeFileSync(file, original + addition, "utf8");
    const mutated = readFileSync(file, "utf8");
    expect(mutated).not.toBe(original);
    expect(mutated.endsWith(addition)).toBe(true);
    const during = await runValidator("validate-content", root);
    writeFileSync(file, original, "utf8");
    expect(readFileSync(file, "utf8")).toBe(original);
    const after = await runValidator("validate-content", root);
    return { during, after };
  });
}

const rejected = (r: ScriptRun) => r.code !== 0;

describe("X4 ルート絶対の図参照は BASE_URL 違反", () => {
  const bad: [string, string][] = [
    [
      "picture/source srcSet",
      `\n\n<picture><source srcSet="/figures/a.png" /></picture>\n`,
    ],
    [
      "svg/image href",
      `\n\n<svg width="10" height="10"><image href="/figures/a.png" /></svg>\n`,
    ],
    [
      "object data",
      `\n\n<object data="/figures/a.png" type="image/png"></object>\n`,
    ],
    [
      "style backgroundImage url",
      `\n\n<div style={{ backgroundImage: "url(/figures/a.png)" }}>背景</div>\n`,
    ],
  ];
  for (const [name, addition] of bad) {
    it(
      `${name} は非 0 で stderr に BASE_URL、戻すと 0`,
      async () => {
        const r = await probe(addition);
        expect(rejected(r.during), r.during.stderr).toBe(true);
        expect(r.during.stderr).toContain("BASE_URL");
        expect(r.after.code, r.after.stderr).toBe(0);
      },
      TIMEOUT,
    );
  }

  it(
    "text コードフェンス内の文字列例は描画されないので 0",
    async () => {
      const addition = [
        "",
        "",
        "```text",
        '<img src="/figures/a.png" alt="例" />',
        '<picture><source srcSet="/figures/a.png" /></picture>',
        '<div style={{ backgroundImage: "url(/figures/a.png)" }} />',
        "```",
        "",
      ].join("\n");
      const r = await probe(addition);
      expect(r.during.code, r.during.stderr).toBe(0);
      expect(r.after.code, r.after.stderr).toBe(0);
    },
    TIMEOUT,
  );
});

describe("X6 math フェンスは検証され、説明が必須", () => {
  it(
    "不正な KaTeX (分数の未完了) は非 0 で stderr に math、戻すと 0",
    async () => {
      const r = await probe("\n\n```math\n\\frac{a}\n```\n");
      expect(rejected(r.during), r.during.stderr).toBe(true);
      expect(r.during.stderr).toMatch(/math/i);
      expect(r.after.code, r.after.stderr).toBe(0);
    },
    TIMEOUT,
  );

  it(
    "正しい数式でも説明がなければ非 0 で stderr に math、戻すと 0",
    async () => {
      const r = await probe("\n\n```math\nz = x + y\n```\n");
      expect(rejected(r.during), r.during.stderr).toBe(true);
      expect(r.during.stderr).toMatch(/math/i);
      expect(r.after.code, r.after.stderr).toBe(0);
    },
    TIMEOUT,
  );

  it(
    "対照: 無害な段落の追記は 0",
    async () => {
      const r = await probe("\n\n補足の段落です。\n");
      expect(r.during.code, r.during.stderr).toBe(0);
      expect(r.after.code, r.after.stderr).toBe(0);
    },
    TIMEOUT,
  );
});
