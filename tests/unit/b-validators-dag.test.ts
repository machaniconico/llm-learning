// AC-G-02 and decision D3: real validate-dag runs on isolated copies (--root).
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
const ENVIRONMENT_FAILURE = /ERR_MODULE_NOT_FOUND|Cannot find (?:module|package)|ERR_UNKNOWN_FILE_EXTENSION|ENOENT[^\n]*scripts[\\/]/;

const ALL_MODULES = [
  { id: "M1-AUTOGRAD", slug: "m1-autograd", isNew: true },
  { id: "M2-BPE", slug: "m2-bpe", isNew: true },
  { id: "M3-ATTN", slug: "m3-attention", isNew: false },
  { id: "M4-GPT", slug: "m4-transformer-gpt", isNew: true },
  { id: "M5-TRAIN", slug: "m5-training-bugzoo", isNew: true },
  { id: "M6-SAMPLE", slug: "m6-sampling-kvcache", isNew: true },
  { id: "M7-SCALE", slug: "m7-scaling-estimation", isNew: true },
  { id: "M8-EVAL", slug: "m8-eval-statistics", isNew: true },
] as const;
const NEW_MODULES = ALL_MODULES.filter((m) => m.isNew);

interface RunResult {
  code: number | null;
  timedOut: boolean;
  stdout: string;
  stderr: string;
}

interface TermRow {
  id: string;
  ja: string;
  en: string;
  definedIn: string;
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
        resolve({ code: typeof error.code === "number" ? error.code : null, timedOut: error.killed === true, stdout, stderr });
      },
    );
  });
}

async function withTree<T>(fn: (root: string) => Promise<T>): Promise<T> {
  const root = await mkdtemp(join(tmpdir(), "b-validate-dag-"));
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

async function mutateFrontmatter(root: string, slug: string, mutate: (data: Record<string, unknown>) => void): Promise<void> {
  const path = modulePath(root, slug);
  const parsed = matter(await readFile(path, "utf8"), {});
  const data = structuredClone(parsed.data) as Record<string, unknown>;
  mutate(data);
  await writeFile(path, matter.stringify(parsed.content, data));
}

async function readManifestPrerequisites(root: string): Promise<Map<string, string[]>> {
  const map = new Map<string, string[]>();
  for (const m of ALL_MODULES) {
    const data = matter(await readFile(modulePath(root, m.slug), "utf8"), {}).data as Record<string, unknown>;
    const prerequisites = data["prerequisites"];
    map.set(m.id, Array.isArray(prerequisites) ? (prerequisites as unknown[]).map(String) : []);
  }
  return map;
}

function transitiveClosure(graph: Map<string, string[]>, id: string): Set<string> {
  const seen = new Set<string>();
  const stack = [...(graph.get(id) ?? [])];
  while (stack.length > 0) {
    const next = stack.pop();
    if (next === undefined || seen.has(next)) continue;
    seen.add(next);
    stack.push(...(graph.get(next) ?? []));
  }
  return seen;
}

async function allTerms(root: string): Promise<TermRow[]> {
  const parsed: unknown = JSON.parse(await readFile(join(root, "src", "content", "glossary", "terms-1b.json"), "utf8"));
  if (!isRecord(parsed) || !Array.isArray(parsed["terms"])) throw new Error("terms-1b.json needs a terms array");
  return (parsed["terms"] as unknown[])
    .filter(isRecord)
    .map((t) => ({ id: String(t["id"]), ja: String(t["ja"]), en: String(t["en"]), definedIn: String(t["definedIn"]) }));
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function splitFrontmatter(raw: string): { head: string; body: string } {
  const match = /^---\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|$)/.exec(raw);
  const head = match?.[0] ?? "";
  return { head, body: raw.slice(head.length) };
}

/** Removes every sentence of the module's prose that mentions the term (the definition sentence included). */
function stripSentencesMentioning(body: string, needle: string): string {
  const sentence = new RegExp(`[^。\\n]*${escapeRegExp(needle)}[^。\\n]*。?`, "g");
  const out: string[] = [];
  let inFence = false;
  let inMath = false;
  for (const line of body.split("\n")) {
    if (/^\s*(```|~~~)/.test(line)) {
      inFence = !inFence;
      out.push(line);
    } else if (!inFence && /^\s*\$\$\s*$/.test(line)) {
      inMath = !inMath;
      out.push(line);
    } else if (inFence || inMath || /^\s*</.test(line) || line.includes("MathExplain")) {
      out.push(line);
    } else {
      out.push(line.replace(sentence, ""));
    }
  }
  return out.join("\n");
}

function assertRejected(res: RunResult, label: string): void {
  expect(res.timedOut, `${label}: validator timed out`).toBe(false);
  expect(res.code, `${label}: expected a non-zero exit status.\nstdout: ${res.stdout}\nstderr: ${res.stderr}`).toBeGreaterThan(0);
  expect(res.stderr.trim().length, `${label}: stderr must describe the violation`).toBeGreaterThan(0);
  expect(res.stderr, `${label}: failure must come from the rule, not from the environment`).not.toMatch(ENVIRONMENT_FAILURE);
}

function assertAccepted(res: RunResult, label: string): void {
  expect(res.timedOut, `${label}: validator timed out`).toBe(false);
  expect(res.code, `${label}: expected exit 0.\nstderr: ${res.stderr}`).toBe(0);
}

function rejects(name: string, mutate: (root: string) => Promise<void>): void {
  it.concurrent(
    name,
    async () => {
      await withTree(async (root) => {
        await mutate(root);
        assertRejected(await runValidator("validate-dag", root), name);
      });
    },
    TIMEOUT,
  );
}

describe("controls: the harness itself does not cause failures", () => {
  it(
    "pristine copy exits 0",
    async () => {
      await withTree(async (root) => {
        assertAccepted(await runValidator("validate-dag", root), "pristine");
      });
    },
    TIMEOUT,
  );

  it(
    "appending a harmless Japanese paragraph still exits 0",
    async () => {
      await withTree(async (root) => {
        const path = modulePath(root, "m8-eval-statistics");
        const raw = await readFile(path, "utf8");
        await writeFile(path, `${raw.replace(/\s*$/, "")}\n\nこの段落は検証の対照用で、他の規則には関係しません。\n`);
        assertAccepted(await runValidator("validate-dag", root), "harmless paragraph");
      });
    },
    TIMEOUT,
  );

  it(
    "re-serialising frontmatter without a change still exits 0",
    async () => {
      await withTree(async (root) => {
        await mutateFrontmatter(root, "m4-transformer-gpt", () => undefined);
        assertAccepted(await runValidator("validate-dag", root), "frontmatter round trip");
      });
    },
    TIMEOUT,
  );

  it(
    "the shipped graph gives every new module M3-ATTN as a transitive prerequisite",
    async () => {
      await withTree(async (root) => {
        const graph = await readManifestPrerequisites(root);
        for (const m of NEW_MODULES) {
          expect(transitiveClosure(graph, m.id).has("M3-ATTN"), `${m.id} must descend from M3-ATTN`).toBe(true);
        }
        expect(graph.get("M3-ATTN")).toEqual([]);
      });
    },
    TIMEOUT,
  );
});

describe("AC-G-02 graph rules", () => {
  rejects("a cycle (M1 requires M4, which requires M1) is rejected", async (root) => {
    await mutateFrontmatter(root, "m1-autograd", (data) => {
      data["prerequisites"] = ["M3-ATTN", "M4-GPT"];
    });
  });

  rejects("an unknown prerequisite id is rejected", async (root) => {
    await mutateFrontmatter(root, "m2-bpe", (data) => {
      data["prerequisites"] = ["M3-ATTN", "M99-UNKNOWN"];
    });
  });

  rejects("a self reference is rejected", async (root) => {
    await mutateFrontmatter(root, "m5-training-bugzoo", (data) => {
      data["prerequisites"] = ["M4-GPT", "M5-TRAIN"];
    });
  });

  rejects("a longer cycle (M3 requires M8) is rejected", async (root) => {
    await mutateFrontmatter(root, "m3-attention", (data) => {
      data["prerequisites"] = ["M8-EVAL"];
    });
  });

  for (const m of NEW_MODULES) {
    rejects(`${m.id}: losing every prerequisite (no M3-ATTN upstream) is rejected`, async (root) => {
      await mutateFrontmatter(root, m.slug, (data) => {
        data["prerequisites"] = [];
      });
    });
  }
});

describe("AC-G-02 term rules over terms-1b.json", () => {
  for (const m of NEW_MODULES) {
    rejects(`${m.id}: removing the sentence that defines its terms is rejected`, async (root) => {
      const path = modulePath(root, m.slug);
      const raw = await readFile(path, "utf8");
      const { head, body } = splitFrontmatter(raw);
      const terms = (await allTerms(root)).filter((t) => t.definedIn === m.id && body.includes(t.ja));
      const target = terms[0];
      if (target === undefined) {
        throw new Error(`${m.id}: terms-1b.json must define a term of this module whose Japanese form appears in its prose`);
      }
      const next = stripSentencesMentioning(body, target.ja);
      if (next === body) throw new Error(`${m.id}: could not remove the definition sentence of ${target.id}`);
      await writeFile(path, head + next);
    });
  }

  rejects("a 1B term used in a module that is not a descendant of its defining module is rejected", async (root) => {
    const graph = await readManifestPrerequisites(root);
    const terms = await allTerms(root);
    const newIds = new Set<string>(NEW_MODULES.map((m) => m.id));
    for (const term of terms) {
      const candidate = NEW_MODULES.find(
        (m) => m.id !== term.definedIn && newIds.has(term.definedIn) && !transitiveClosure(graph, m.id).has(term.definedIn),
      );
      if (candidate === undefined) continue;
      const path = modulePath(root, candidate.slug);
      const raw = await readFile(path, "utf8");
      await writeFile(path, `${raw.replace(/\s*$/, "")}\n\n補足として、${term.ja}（${term.en}）を使った説明を置きます。\n`);
      return;
    }
    throw new Error("no (term, module) pair where the module is not a descendant of the defining module");
  });
});
