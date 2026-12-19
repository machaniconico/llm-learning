// AC-G-01, AC-G-07, X4, X6 and 1B content rules: real validate-content runs on isolated copies (--root).
// Only src/content and public/figures are copied (decision D9). The real tree is never modified.
// Contract: .omc/r3-1b/domain-contracts.md section 4. Exhaustive variants live in .omc/r3-1b/private/.
import { execFile } from "node:child_process";
import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import matter from "gray-matter";
import { describe, expect, it } from "vitest";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const TIMEOUT = 240_000;
const STAGES = ["derive", "implement", "debug", "estimate", "defend"] as const;
const ENVIRONMENT_FAILURE = /ERR_MODULE_NOT_FOUND|Cannot find (?:module|package)|ERR_UNKNOWN_FILE_EXTENSION|ENOENT[^\n]*scripts[\\/]/;

interface NewModule {
  id: string;
  slug: string;
  phase: number;
  index: number;
}

const NEW_MODULES: readonly NewModule[] = [
  { id: "M1-AUTOGRAD", slug: "m1-autograd", phase: 0 },
  { id: "M2-BPE", slug: "m2-bpe", phase: 0 },
  { id: "M4-GPT", slug: "m4-transformer-gpt", phase: 2 },
  { id: "M5-TRAIN", slug: "m5-training-bugzoo", phase: 2 },
  { id: "M6-SAMPLE", slug: "m6-sampling-kvcache", phase: 3 },
  { id: "M7-SCALE", slug: "m7-scaling-estimation", phase: 4 },
  { id: "M8-EVAL", slug: "m8-eval-statistics", phase: 4 },
].map((m, index) => ({ ...m, index }));

const VIGNETTE_IDS = [
  "m1-autograd-vignette",
  "m2-bpe-vignette",
  "m4-transformer-gpt-vignette",
  "m5-training-bugzoo-vignette",
  "m6-sampling-kvcache-vignette",
  "m7-scaling-estimation-vignette",
  "m8-eval-statistics-vignette",
  "mini-capstone-vignette",
] as const;

interface RunResult {
  code: number | null;
  timedOut: boolean;
  stdout: string;
  stderr: string;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function runValidator(script: "validate-content" | "validate-dag", root: string): Promise<RunResult> {
  return new Promise((resolve) => {
    execFile(
      process.execPath,
      ["--import", "tsx", join(ROOT, "scripts", `${script}.ts`), "--root", root],
      { cwd: ROOT, timeout: 170_000, maxBuffer: 64 * 1024 * 1024, env: { ...process.env, NO_COLOR: "1", FORCE_COLOR: "0" } },
      (error, stdout, stderr) => {
        if (error === null) {
          resolve({ code: 0, timedOut: false, stdout, stderr });
          return;
        }
        resolve({
          code: typeof error.code === "number" ? error.code : null,
          timedOut: error.killed === true,
          stdout,
          stderr,
        });
      },
    );
  });
}

async function withTree<T>(fn: (root: string) => Promise<T>): Promise<T> {
  const root = await mkdtemp(join(tmpdir(), "b-validate-content-"));
  try {
    await mkdir(join(root, "src"), { recursive: true });
    await mkdir(join(root, "public"), { recursive: true });
    await cp(join(ROOT, "src", "content"), join(root, "src", "content"), { recursive: true });
    await cp(join(ROOT, "public", "figures"), join(root, "public", "figures"), { recursive: true });
    return await fn(root);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}

function modulePath(root: string, slug: string): string {
  return join(root, "src", "content", "modules", `${slug}.mdx`);
}

function contentPath(root: string, rel: string): string {
  return join(root, "src", "content", rel);
}

async function readJsonFile(path: string): Promise<Record<string, unknown>> {
  const parsed: unknown = JSON.parse(await readFile(path, "utf8"));
  if (!isRecord(parsed)) throw new Error(`${path} must hold a JSON object`);
  return parsed;
}

async function writeJsonFile(path: string, value: unknown): Promise<void> {
  await writeFile(path, `${JSON.stringify(value, null, 2)}\n`);
}

async function mutateFrontmatter(root: string, slug: string, mutate: (data: Record<string, unknown>) => void): Promise<void> {
  const path = modulePath(root, slug);
  const parsed = matter(await readFile(path, "utf8"), {});
  const data = structuredClone(parsed.data) as Record<string, unknown>;
  mutate(data);
  await writeFile(path, matter.stringify(parsed.content, data));
}

async function appendToFile(path: string, text: string): Promise<void> {
  const raw = await readFile(path, "utf8");
  await writeFile(path, `${raw.replace(/\s*$/, "")}\n\n${text}\n`);
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function splitFrontmatter(raw: string): { head: string; body: string } {
  const match = /^---\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|$)/.exec(raw);
  const head = match?.[0] ?? "";
  return { head, body: raw.slice(head.length) };
}

/** Applies fn to prose lines only: not code fences, display math, or JSX/MDX tag lines. */
function mapProseLines(body: string, fn: (line: string) => string): string {
  const out: string[] = [];
  let inFence = false;
  let inMath = false;
  for (const line of body.split("\n")) {
    if (/^\s*(```|~~~)/.test(line)) {
      inFence = !inFence;
      out.push(line);
      continue;
    }
    if (!inFence && /^\s*\$\$\s*$/.test(line)) {
      inMath = !inMath;
      out.push(line);
      continue;
    }
    if (inFence || inMath || /^\s*</.test(line) || line.includes("MathExplain")) {
      out.push(line);
      continue;
    }
    out.push(fn(line));
  }
  return out.join("\n");
}

interface TermRow {
  id: string;
  ja: string;
  en: string;
  definedIn: string;
}

async function termsOf(root: string, moduleId: string): Promise<TermRow[]> {
  const file = await readJsonFile(contentPath(root, "glossary/terms-1b.json"));
  const terms = file["terms"];
  if (!Array.isArray(terms)) throw new Error("terms-1b.json needs a terms array");
  return (terms as unknown[])
    .filter((t): t is Record<string, unknown> => isRecord(t) && t["definedIn"] === moduleId)
    .map((t) => ({ id: String(t["id"]), ja: String(t["ja"]), en: String(t["en"]), definedIn: moduleId }));
}

/** Removes the English first-use gloss of every term of this module that appears in its prose. */
async function removeFirstUseEnglish(root: string, moduleId: string, slug: string): Promise<void> {
  const path = modulePath(root, slug);
  const raw = await readFile(path, "utf8");
  const { head, body } = splitFrontmatter(raw);
  const terms = (await termsOf(root, moduleId)).filter((t) => new RegExp(escapeRegExp(t.en), "i").test(body));
  if (terms.length === 0) {
    throw new Error(`${moduleId}: no term of this module in terms-1b.json has its English form in the mdx prose`);
  }
  let next = body;
  for (const term of terms) {
    const parenthetical = new RegExp(`[（(]\\s*${escapeRegExp(term.en)}\\s*[）)]`, "gi");
    next = mapProseLines(next, (line) => line.replace(parenthetical, ""));
  }
  if (next === body) {
    for (const term of terms) {
      const bare = new RegExp(escapeRegExp(term.en), "gi");
      next = mapProseLines(next, (line) => line.replace(bare, term.ja));
    }
  }
  if (next === body) throw new Error(`${moduleId}: could not remove any English gloss`);
  await writeFile(path, head + next);
}

function bumpFirstNumber(value: unknown): { value: unknown; changed: boolean } {
  if (typeof value === "number") return { value: value + Math.max(1, Math.abs(value)), changed: true };
  if (Array.isArray(value)) {
    const out: unknown[] = [];
    let changed = false;
    for (const item of value as unknown[]) {
      if (changed) {
        out.push(item);
        continue;
      }
      const result = bumpFirstNumber(item);
      out.push(result.value);
      changed = result.changed;
    }
    return { value: out, changed };
  }
  if (isRecord(value)) {
    const out: Record<string, unknown> = {};
    let changed = false;
    for (const [key, item] of Object.entries(value)) {
      if (changed) {
        out[key] = item;
        continue;
      }
      const result = bumpFirstNumber(item);
      out[key] = result.value;
      changed = result.changed;
    }
    return { value: out, changed };
  }
  return { value, changed: false };
}

async function tamperFirstMathResult(root: string, slug: string): Promise<void> {
  const path = modulePath(root, slug);
  const raw = await readFile(path, "utf8");
  const match = /(<MathExplain\b[\s\S]*?\bresult\s*=\s*')([^']*)(')/.exec(raw);
  if (match === null) {
    throw new Error(`${slug}: no <MathExplain ... result='...' /> found; Stage B needs a display formula with its explanation`);
  }
  const bumped = bumpFirstNumber(JSON.parse(match[2] ?? "null"));
  if (!bumped.changed) throw new Error(`${slug}: the first MathExplain result holds no number`);
  const replaced = `${raw.slice(0, match.index)}${match[1] ?? ""}${JSON.stringify(bumped.value)}${match[3] ?? ""}${raw.slice(match.index + match[0].length)}`;
  await writeFile(path, replaced);
}

function assertRejected(res: RunResult, label: string, pattern?: RegExp): void {
  expect(res.timedOut, `${label}: validator timed out`).toBe(false);
  expect(res.code, `${label}: expected a non-zero exit status.\nstdout: ${res.stdout}\nstderr: ${res.stderr}`).toBeGreaterThan(0);
  expect(res.stderr.trim().length, `${label}: stderr must describe the violation`).toBeGreaterThan(0);
  expect(res.stderr, `${label}: failure must come from the rule, not from the environment`).not.toMatch(ENVIRONMENT_FAILURE);
  if (pattern !== undefined) expect(res.stderr, label).toMatch(pattern);
}

function assertAccepted(res: RunResult, label: string): void {
  expect(res.timedOut, `${label}: validator timed out`).toBe(false);
  expect(res.code, `${label}: expected exit 0.\nstderr: ${res.stderr}`).toBe(0);
}

function rejects(name: string, mutate: (root: string) => Promise<void>, pattern?: RegExp): void {
  it.concurrent(
    name,
    async () => {
      await withTree(async (root) => {
        await mutate(root);
        assertRejected(await runValidator("validate-content", root), name, pattern);
      });
    },
    TIMEOUT,
  );
}

describe("controls: the harness itself does not cause failures", () => {
  it(
    "pristine copy of src/content and public/figures exits 0",
    async () => {
      await withTree(async (root) => {
        assertAccepted(await runValidator("validate-content", root), "pristine");
      });
    },
    TIMEOUT,
  );

  it(
    "appending a harmless Japanese paragraph still exits 0",
    async () => {
      await withTree(async (root) => {
        await appendToFile(modulePath(root, "m1-autograd"), "この段落は検証の対照用で、他の規則には関係しません。");
        assertAccepted(await runValidator("validate-content", root), "harmless paragraph");
      });
    },
    TIMEOUT,
  );

  it(
    "re-serialising the frontmatter without a change still exits 0",
    async () => {
      await withTree(async (root) => {
        await mutateFrontmatter(root, "m6-sampling-kvcache", () => undefined);
        assertAccepted(await runValidator("validate-content", root), "frontmatter round trip");
      });
    },
    TIMEOUT,
  );
});

describe("AC-G-01 manifest rules for every new module", () => {
  for (const m of NEW_MODULES) {
    const stage = STAGES[m.index % STAGES.length] ?? "derive";

    rejects(`${m.id}: fewer than 3 objectives is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        const objectives = data["objectives"];
        if (!Array.isArray(objectives)) throw new Error("objectives must be an array");
        data["objectives"] = (objectives as unknown[]).slice(0, 2);
      });
    });

    rejects(`${m.id}: fewer than 2 sources is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        const sources = data["sources"];
        if (!Array.isArray(sources)) throw new Error("sources must be an array");
        data["sources"] = (sources as unknown[]).slice(0, 1);
      });
    });

    rejects(`${m.id}: removing ladder stage "${stage}" is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        const ladder = data["ladder"];
        if (!isRecord(ladder)) throw new Error("ladder must be an object");
        Reflect.deleteProperty(ladder, stage);
      });
    });

    rejects(`${m.id}: D1 mismatch on tier is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        data["tier"] = "B";
      });
    });

    rejects(`${m.id}: D1 mismatch on phase is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        data["phase"] = m.phase + 1;
      });
    });

    rejects(`${m.id}: D1 mismatch on prerequisites is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        data["prerequisites"] = [];
      });
    });

    rejects(`${m.id}: D1 mismatch on the implement exercise id is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        const ladder = data["ladder"];
        if (!isRecord(ladder) || !isRecord(ladder["implement"])) throw new Error("ladder.implement must be an object");
        ladder["implement"]["exerciseId"] = `${m.slug}-other`;
      });
    });
  }

  rejects("a ninth module file is rejected (exactly eight modules)", async (root) => {
    const source = modulePath(root, "m1-autograd");
    const parsed = matter(await readFile(source, "utf8"), {});
    const data = structuredClone(parsed.data) as Record<string, unknown>;
    data["id"] = "M9-EXTRA";
    data["slug"] = "m9-extra";
    await writeFile(modulePath(root, "m9-extra"), matter.stringify(parsed.content, data));
  });

  rejects("removing a module file leaves seven and is rejected", async (root) => {
    await rm(modulePath(root, "m7-scaling-estimation"));
  });
});

describe("AC-G-07 KaTeX and bilingual first use for every new module", () => {
  for (const m of NEW_MODULES) {
    rejects(`${m.id}: an inline formula KaTeX cannot parse is rejected`, async (root) => {
      await appendToFile(modulePath(root, m.slug), "不正な式の確認です。$\\frac{1}{$ という式です。");
    });

    rejects(`${m.id}: removing the English first use of its terms is rejected`, async (root) => {
      await removeFirstUseEnglish(root, m.id, m.slug);
    });
  }

  rejects("mini-capstone.mdx: an inline formula KaTeX cannot parse is rejected", async (root) => {
    await appendToFile(contentPath(root, "modules/mini-capstone.mdx"), "不正な式の確認です。$\\frac{1}{$ という式です。");
  });
});

describe("X6 plain-language math for every new module and mini-capstone", () => {
  for (const m of NEW_MODULES) {
    rejects(
      `${m.id}: a display formula without an explanation is rejected`,
      async (root) => {
        await appendToFile(modulePath(root, m.slug), "$$\nx^{2} = x \\cdot x\n$$");
      },
      /math/i,
    );

    rejects(
      `${m.id}: an explanation result that disagrees with the recomputation is rejected`,
      async (root) => {
        await tamperFirstMathResult(root, m.slug);
      },
      /math/i,
    );
  }

  rejects(
    "mini-capstone.mdx: a display formula without an explanation is rejected",
    async (root) => {
      await appendToFile(contentPath(root, "modules/mini-capstone.mdx"), "$$\nx^{2} = x \\cdot x\n$$");
    },
    /math/i,
  );
});

describe("X4 BASE_URL rule applies to every new module", () => {
  for (const m of NEW_MODULES) {
    rejects(
      `${m.id}: a Markdown image with a root-absolute path is rejected`,
      async (root) => {
        await appendToFile(modulePath(root, m.slug), "![図](/llm-learning/figures/example.png)");
      },
      /BASE_URL/,
    );

    rejects(
      `${m.id}: an img tag with a figures literal is rejected`,
      async (root) => {
        await appendToFile(modulePath(root, m.slug), '<img src="figures/example.png" alt="図" />');
      },
      /BASE_URL/,
    );
  }

  rejects(
    "mini-capstone.mdx: a Markdown image with an absolute URL is rejected",
    async (root) => {
      await appendToFile(contentPath(root, "modules/mini-capstone.mdx"), "![図](https://example.com/figures/example.png)");
    },
    /BASE_URL/,
  );
});

describe("diagnostic distribution is enforced by content:validate", () => {
  async function mutateDiagnostic(root: string, mutate: (questions: Record<string, unknown>[]) => Record<string, unknown>[]): Promise<void> {
    const path = contentPath(root, "quizzes/diagnostic-30q.json");
    const file = await readJsonFile(path);
    const questions = file["questions"];
    if (!Array.isArray(questions)) throw new Error("questions must be an array");
    file["questions"] = mutate(questions as Record<string, unknown>[]);
    await writeJsonFile(path, file);
  }

  rejects("a diagnostic with 29 questions is rejected", async (root) => {
    await mutateDiagnostic(root, (q) => q.slice(0, 29));
  });

  rejects("a diagnostic with 31 questions is rejected", async (root) => {
    await mutateDiagnostic(root, (q) => {
      const last = q[q.length - 1];
      if (last === undefined) throw new Error("no questions");
      return [...q, { ...last, id: `${String(last["id"])}-extra` }];
    });
  });

  rejects("moving one M1 question to M2 breaks the 4,3,... distribution and is rejected", async (root) => {
    await mutateDiagnostic(root, (q) => {
      const target = q.find((entry) => entry["moduleId"] === "M1-AUTOGRAD");
      if (target === undefined) throw new Error("no M1 question");
      target["moduleId"] = "M2-BPE";
      return q;
    });
  });

  rejects("moving one M8 question to M3 (still 30 in total) is rejected", async (root) => {
    await mutateDiagnostic(root, (q) => {
      const target = q.find((entry) => entry["moduleId"] === "M8-EVAL");
      if (target === undefined) throw new Error("no M8 question");
      target["moduleId"] = "M3-ATTN";
      return q;
    });
  });
});

describe("Fermi templates are validated by content:validate", () => {
  const FILE = "estimates/fermi-templates.json";

  async function mutateTemplates(root: string, mutate: (templates: Record<string, unknown>[]) => void): Promise<void> {
    const path = contentPath(root, FILE);
    const file = await readJsonFile(path);
    const templates = file["templates"];
    if (!Array.isArray(templates)) throw new Error("templates must be an array");
    mutate(templates as Record<string, unknown>[]);
    await writeJsonFile(path, file);
  }

  function at(templates: Record<string, unknown>[], index: number): Record<string, unknown> {
    const entry = templates[Math.min(index, templates.length - 1)];
    if (entry === undefined) throw new Error("no templates");
    return entry;
  }

  rejects("fewer than 30 templates is rejected", async (root) => {
    await mutateTemplates(root, (templates) => {
      templates.splice(29);
    });
  });

  for (const [label, position] of [["first", 0], ["middle", 15], ["last", Number.MAX_SAFE_INTEGER]] as const) {
    rejects(`a ${label} template whose reference answer is doubled is rejected`, async (root) => {
      await mutateTemplates(root, (templates) => {
        const target = at(templates, position === Number.MAX_SAFE_INTEGER ? templates.length - 1 : position);
        target["answer"] = Number(target["answer"]) * 2;
      });
    });
  }

  rejects("a template whose reference answer is not a number is rejected", async (root) => {
    await mutateTemplates(root, (templates) => {
      at(templates, 3)["answer"] = null;
    });
  });

  rejects("a template with an empty assumptions list is rejected", async (root) => {
    await mutateTemplates(root, (templates) => {
      at(templates, 4)["assumptions"] = [];
    });
  });

  rejects("a template whose only assumption is blank is rejected", async (root) => {
    await mutateTemplates(root, (templates) => {
      at(templates, 5)["assumptions"] = ["   "];
    });
  });

  rejects("a template with an unknown kind is rejected", async (root) => {
    await mutateTemplates(root, (templates) => {
      at(templates, 6)["kind"] = "not-a-kind";
    });
  });
});

describe("generated image manifest is checked for the new vignettes", () => {
  async function figureEntry(root: string, id: string): Promise<{ file: Record<string, unknown>; entry: Record<string, unknown>; path: string }> {
    const path = contentPath(root, "figures/generated.json");
    const file = await readJsonFile(path);
    const figures = file["figures"];
    if (!Array.isArray(figures)) throw new Error("figures must be an array");
    const entry = (figures as unknown[]).find((f): f is Record<string, unknown> => isRecord(f) && f["id"] === id);
    if (entry === undefined) throw new Error(`figure ${id} is not registered`);
    return { file, entry, path };
  }

  for (const id of VIGNETTE_IDS) {
    rejects(`${id}: a changed image byte (sha256 mismatch) is rejected`, async (root) => {
      const { entry } = await figureEntry(root, id);
      const imagePath = join(root, "public", String(entry["file"]));
      const bytes = await readFile(imagePath);
      const last = bytes.length - 1;
      bytes[last] = (bytes[last] ?? 0) ^ 0xff;
      await rm(imagePath);
      await writeFile(imagePath, bytes);
    });

    rejects(`${id}: an empty alt text is rejected`, async (root) => {
      const { file, entry, path } = await figureEntry(root, id);
      entry["alt"] = "";
      await writeJsonFile(path, file);
    });
  }

  rejects("a registered vignette whose image file is missing is rejected", async (root) => {
    const { entry } = await figureEntry(root, "m5-training-bugzoo-vignette");
    await rm(join(root, "public", String(entry["file"])));
  });

  rejects("a vignette whose sha256 string is wrong is rejected", async (root) => {
    const { file, entry, path } = await figureEntry(root, "m6-sampling-kvcache-vignette");
    entry["sha256"] = "0".repeat(64);
    await writeJsonFile(path, file);
  });
});
