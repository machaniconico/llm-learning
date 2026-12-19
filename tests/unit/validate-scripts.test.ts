import { rmSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  editJson,
  editMdxFrontmatter,
  runValidator,
  withContentTree,
  writeAdditionalModule,
} from "../helpers/content-tree";

const SLOW = 240_000;

function contentFile(root: string, ...parts: string[]): string {
  return path.join(root, "src", "content", ...parts);
}

describe("AC-G-01 / AC-G-07 content:validate", () => {
  it("passes on the committed content", async () => {
    const out = await runValidator("validate-content", null);
    expect(out.code, out.stderr).toBe(0);
  }, SLOW);

  it("passes on an untouched copy of the content tree", async () => {
    await withContentTree(async (root) => {
      const out = await runValidator("validate-content", root);
      expect(out.code, out.stderr).toBe(0);
    });
  }, SLOW);

  it.each([
    [
      "an objective is dropped below three",
      (root: string) =>
        editMdxFrontmatter(
          contentFile(root, "modules", "m3-attention.mdx"),
          (data) => {
            data.objectives = (data.objectives as unknown[]).slice(0, 2);
          },
        ),
    ],
    [
      "sources drop below two",
      (root: string) =>
        editMdxFrontmatter(
          contentFile(root, "modules", "m3-attention.mdx"),
          (data) => {
            data.sources = (data.sources as unknown[]).slice(0, 1);
          },
        ),
    ],
    [
      "a ladder stage is removed",
      (root: string) =>
        editMdxFrontmatter(
          contentFile(root, "modules", "m3-attention.mdx"),
          (data) => {
            delete (data.ladder as Record<string, unknown>).defend;
          },
        ),
    ],
    [
      "a KaTeX expression is invalid",
      (root: string) =>
        editMdxFrontmatter(
          contentFile(root, "modules", "m3-attention.mdx"),
          (_data, content) => `${content}\n\n$$\\undefinedmacro{x}$$\n`,
        ),
    ],
    [
      "a glossary term has no English counterpart",
      (root: string) =>
        editJson(contentFile(root, "glossary", "terms.json"), (data) => {
          const terms = data.terms as { en: string }[];
          if (terms[0]) {
            terms[0].en = "";
          }
        }),
    ],
    [
      "a figure hash does not match",
      (root: string) =>
        editJson(contentFile(root, "figures", "generated.json"), (data) => {
          const figures = data.figures as { sha256: string }[];
          if (figures[0]) {
            const first = figures[0].sha256;
            figures[0].sha256 = `${first[0] === "0" ? "1" : "0"}${first.slice(1)}`;
          }
        }),
    ],
    [
      "a figure loses its alt text",
      (root: string) =>
        editJson(contentFile(root, "figures", "generated.json"), (data) => {
          const figures = data.figures as Record<string, unknown>[];
          if (figures[0]) {
            delete figures[0].alt;
          }
        }),
    ],
    [
      "a figure alt text is blank",
      (root: string) =>
        editJson(contentFile(root, "figures", "generated.json"), (data) => {
          const figures = data.figures as { alt: string }[];
          if (figures[0]) {
            figures[0].alt = "   ";
          }
        }),
    ],
    [
      "a figure alt text is not Japanese",
      (root: string) =>
        editJson(contentFile(root, "figures", "generated.json"), (data) => {
          const figures = data.figures as { alt: string }[];
          if (figures[0]) {
            figures[0].alt = "A diagram of attention";
          }
        }),
    ],
    [
      "a figure file is missing",
      (root: string) => {
        editJson(contentFile(root, "figures", "generated.json"), (data) => {
          const figures = data.figures as { file: string }[];
          if (figures[0]) {
            rmSync(path.join(root, "public", figures[0].file), { force: true });
          }
        });
      },
    ],
    [
      "a figure is not marked conceptual",
      (root: string) =>
        editJson(contentFile(root, "figures", "generated.json"), (data) => {
          const figures = data.figures as { kind: string }[];
          if (figures[0]) {
            figures[0].kind = "chart";
          }
        }),
    ],
  ])("exits non-zero when %s", async (_label, tamper) => {
    await withContentTree(async (root) => {
      tamper(root);
      const out = await runValidator("validate-content", root);
      expect(out.code).not.toBe(0);
    });
  }, SLOW);
});

describe("AC-G-02 curriculum:validate", () => {
  it("passes on the committed content (M3 is the single root)", async () => {
    const out = await runValidator("validate-dag", null);
    expect(out.code, out.stderr).toBe(0);
  }, SLOW);

  it("rejects a prerequisite cycle", async () => {
    await withContentTree(async (root) => {
      writeAdditionalModule(root, "X1-TEST", "x1-test", ["M3-ATTN"]);
      editMdxFrontmatter(
        contentFile(root, "modules", "m3-attention.mdx"),
        (data) => {
          data.prerequisites = ["X1-TEST"];
        },
      );
      const out = await runValidator("validate-dag", root);
      expect(out.code).not.toBe(0);
    });
  }, SLOW);

  it("rejects a reference to an unknown module", async () => {
    await withContentTree(async (root) => {
      editMdxFrontmatter(
        contentFile(root, "modules", "m3-attention.mdx"),
        (data) => {
          data.prerequisites = ["M9-NOPE"];
        },
      );
      const out = await runValidator("validate-dag", root);
      expect(out.code).not.toBe(0);
    });
  }, SLOW);

  it("rejects a term defined in a module that does not exist", async () => {
    await withContentTree(async (root) => {
      editJson(contentFile(root, "glossary", "terms.json"), (data) => {
        const terms = data.terms as { definedIn: string }[];
        if (terms[0]) {
          terms[0].definedIn = "M9-NOPE";
        }
      });
      const out = await runValidator("validate-dag", root);
      expect(out.code).not.toBe(0);
    });
  }, SLOW);

  it("accepts an added module that depends on M3 without a cycle", async () => {
    await withContentTree(async (root) => {
      writeAdditionalModule(root, "X1-TEST", "x1-test", ["M3-ATTN"]);
      const out = await runValidator("validate-dag", root);
      expect(out.code, out.stderr).toBe(0);
    });
  }, SLOW);
});
