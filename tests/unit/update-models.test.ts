import { afterEach, beforeEach, it, expect, vi } from "vitest";
import {
  mkdtempSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
  rmSync,
  readdirSync,
  statSync,
} from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import matter from "gray-matter";
import { update, normalize } from "../../scripts/update-models";
import data from "../../src/content/models/catalog.json";
import fixture from "../fixtures/models-api.json";
let root: string, file: string, api: string, args: string[];
const initial = JSON.stringify({ ...data, snapshot: null });
const read = () => readFileSync(file, "utf8");
const network = vi.fn();
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "models-"));
  mkdirSync(join(root, "src/content/models"), { recursive: true });
  file = join(root, "src/content/models/catalog.json");
  api = join(root, "api.json");
  args = ["--fixture", api, "--root", root];
  writeFileSync(file, initial);
  writeFileSync(api, JSON.stringify(fixture));
  vi.stubGlobal("fetch", network.mockReset());
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  rmSync(root, { recursive: true, force: true });
});
it("offline dry run, replace and no-op preserve annotations and timestamps", async () => {
  await update([...args, "--dry-run"]);
  expect(read()).toBe(initial);
  expect(readdirSync(join(root, "src/content/models"))).toEqual([
    "catalog.json",
  ]);
  await update(args);
  const saved = read(),
    time = statSync(file).mtimeMs;
  expect(JSON.parse(saved).curated).toEqual(data.curated);
  expect(JSON.parse(saved).snapshot.huggingFace[0].rank).toBe(2);
  await update(args);
  expect(read()).toBe(saved);
  expect(statSync(file).mtimeMs).toBe(time);
  expect(network).not.toHaveBeenCalled();
});
it("does not replace on malformed, partial, duplicate or paginated responses", async () => {
  for (const raw of [
    "{",
    ...[
      { ...fixture, huggingFace: [] },
      { ...fixture, openRouter: { data: [] } },
      { ...fixture, huggingFace: [{}] },
      {
        ...fixture,
        huggingFace: [...fixture.huggingFace, fixture.huggingFace[0]],
      },
      {
        ...fixture,
        openRouter: { ...fixture.openRouter, links: { next: "next" } },
      },
    ].map((x) => JSON.stringify(x)),
  ]) {
    writeFileSync(api, raw);
    await expect(update(args)).rejects.toThrow();
    expect(read()).toBe(initial);
  }
  for (const extra of [
    ["--root", root],
    ["--dry-run", "--dry-run"],
    ["--unknown"],
    ["--fixture"],
  ])
    await expect(update([...args, ...extra])).rejects.toThrow();
  expect(network).not.toHaveBeenCalled();
});
it("fails safely on write conflict and concurrent edits", async () => {
  const tmp = file + "." + process.pid + ".tmp";
  writeFileSync(tmp, "busy");
  await expect(update(args)).rejects.toThrow();
  expect(read()).toBe(initial);
  rmSync(tmp);
  network
    .mockResolvedValueOnce(Response.json(fixture.openRouter))
    .mockImplementationOnce(() => {
      writeFileSync(file, initial + " ");
      return Response.json(fixture.huggingFace);
    });
  await expect(update(["--root", root])).rejects.toThrow(/変更/);
  expect(read()).toBe(initial + " ");
});
it("retries once and aborts on a one-sided failure", async () => {
  network
    .mockResolvedValueOnce(Response.json(fixture.openRouter))
    .mockImplementation(
      () =>
        new Response(null, { status: 503, headers: { "Retry-After": "0" } }),
    );
  await expect(update(["--root", root])).rejects.toThrow(/503/);
  expect(network).toHaveBeenCalledTimes(3);
  expect(read()).toBe(initial);
});
it("warns on invalid prices and preserves explicit zero", () => {
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  for (const prompt of ["", "-2", "NaN", "1e-999", "Infinity"]) {
    expect(
      normalize({
        ...fixture,
        openRouter: {
          data: [{ id: "a/b", pricing: { prompt, completion: "0" } }],
        },
      }).openRouter[0]?.pricingUsdPerToken,
    ).toEqual({ prompt: null, completion: 0 });
  }
  expect(warn).toHaveBeenCalledTimes(5);
});
it.each([
  "<https://openrouter.ai/api/v1/models?page=2>; rel=next",
  '<prev>; rel="prev", <page2>; rel="next"',
  '<page2>; title="other"; REL = "alternate NEXT"',
  '<https://openrouter.ai/api/v1/models?page=2>; rel="ne\\xt"',
])("rejects incomplete OpenRouter Link %s before saving", async (Link) => {
  network.mockResolvedValueOnce(
    Response.json(fixture.openRouter, { headers: { Link } }),
  );
  await expect(update(["--root", root])).rejects.toThrow(/OpenRouter.*不完全/);
  expect(network).toHaveBeenCalledTimes(1);
  expect(read()).toBe(initial);
});

it("rejects underflow in the saved catalog before updating", async () => {
  await update(args);
  const saved = read().replace('"prompt": 0,', '"prompt": 1e-999,');
  expect(saved).toContain('"prompt": 1e-999');
  writeFileSync(file, saved);
  await expect(update(["--root", root])).rejects.toThrow(
    /数値のアンダーフロー/,
  );
  expect(network).not.toHaveBeenCalled();
  expect(read()).toBe(saved);
});

it.each(["fixture", "HTTP"])(
  "detects price underflow in raw %s JSON",
  async (source) => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const router = `{"data":[
    {"id":"lab/a","pricing":{"prompt":1e-999,"completion":0}},
    {"id":"lab/b","pricing":{"prompt":0.0,"completion":2E-999}},
    {"id":"lab/c","pricing":{"prompt":"0","completion":0e-999}}
  ]}`;
    if (source === "fixture") {
      writeFileSync(
        api,
        `{"openRouter":${router},"huggingFace":${JSON.stringify(fixture.huggingFace)}}`,
      );
      await update(args);
    } else {
      network
        .mockResolvedValueOnce(
          new Response(router, {
            headers: { Link: '<page1>; rel="prev"; title="; rel=next"' },
          }),
        )
        .mockResolvedValueOnce(
          Response.json(fixture.huggingFace, {
            headers: { Link: "<page2>; rel=next" },
          }),
        );
      await update(["--root", root]);
    }
    expect(JSON.parse(read()).snapshot.openRouter).toMatchObject([
      { pricingUsdPerToken: { prompt: null, completion: 0 } },
      { pricingUsdPerToken: { prompt: 0, completion: null } },
      { pricingUsdPerToken: { prompt: 0, completion: 0 } },
    ]);
    expect(warn).toHaveBeenCalledTimes(2);
    expect(warn).toHaveBeenCalledWith(
      "lab/a",
      expect.stringContaining("単価"),
      "1e-999",
    );
    expect(warn).toHaveBeenCalledWith(
      "lab/b",
      expect.stringContaining("単価"),
      "2E-999",
    );
  },
);

function readWorkflow(filename: string) {
  const yaml = readFileSync(
    new URL(`../../.github/workflows/${filename}`, import.meta.url),
    "utf8",
  );
  return matter(`---\n${yaml}\n---\n`).data;
}

it("validates and publishes catalog updates through a dedicated PR branch", () => {
  const workflow = readWorkflow("update-models.yml");
  expect(workflow.name).toBe("Update Models Catalog");
  expect(workflow.on).toEqual({
    schedule: [{ cron: "0 21 * * 0" }],
    workflow_dispatch: null,
  });
  expect(workflow.permissions).toEqual({
    contents: "write",
    "pull-requests": "write",
  });
  expect(workflow.concurrency).toEqual({
    group: "update-models-catalog",
    "cancel-in-progress": false,
  });

  expect(Object.keys(workflow.jobs)).toEqual(["update"]);
  const job = workflow.jobs.update;
  expect(job["timeout-minutes"]).toBe(15);
  expect(job).not.toHaveProperty("permissions");
  expect(job.steps.slice(0, 3)).toEqual([
    {
      uses: "actions/checkout@v7",
      with: { ref: "main", "persist-credentials": false },
    },
    { uses: "pnpm/action-setup@v6" },
    {
      uses: "actions/setup-node@v7",
      with: { "node-version": 24, cache: "pnpm" },
    },
  ]);
  expect(job.steps.at(-1)).toMatchObject({
    shell: "bash",
    env: { GH_TOKEN: "${{ secrets.GITHUB_TOKEN }}" },
  });
  const commands = job.steps.flatMap((step: { run?: string }) =>
    step.run ? [step.run] : [],
  );
  expect(commands).toEqual([
    "pnpm install --frozen-lockfile",
    "pnpm models:update",
    "pnpm exec prettier --write src/content/models/catalog.json",
    "pnpm format:check && pnpm content:validate && pnpm exec vitest run tests/unit/models-catalog.test.ts tests/unit/update-models.test.ts",
    expect.stringContaining(
      "gh pr create --base main --head chore/update-models-catalog",
    ),
  ]);
  expect(commands.at(-1)).toMatch(/^set -euo pipefail\n/);
  expect(commands.at(-1)).toContain(
    [
      "if git diff --quiet -- src/content/models/catalog.json; then",
      "  exit 0",
      "else",
      "  diff_status=$?",
      '  if [ "$diff_status" -ne 1 ]; then',
      '    exit "$diff_status"',
      "  fi",
      "fi",
    ].join("\n"),
  );
  expect(commands.join("\n").match(/\bgit\s+push\b[^\r\n]*/g)).toEqual([
    "git push --force-with-lease origin HEAD:chore/update-models-catalog",
  ]);
});

it.each([
  ["ci.yml", "Gate 1A"],
  ["deploy.yml", "Pages"],
])("%s parses as YAML and uses no deprecated action versions", (file, name) => {
  const workflow = readWorkflow(file);
  expect(workflow.name).toBe(name);
  const actions = Object.values(
    workflow.jobs as Record<string, { steps?: { uses?: string }[] }>,
  ).flatMap((job) => job.steps?.flatMap((step) => step.uses ?? []) ?? []);
  expect(actions.length).toBeGreaterThan(0);
  for (const action of actions) {
    if (
      /^actions\/(?:upload-pages-artifact|deploy-pages)@v5(?:\.|$)/.test(action)
    ) {
      continue;
    }
    expect(action).not.toMatch(
      /^(?:actions\/[^@]+|pnpm\/action-setup)@v[45](?:\.|$)/,
    );
    expect(action).not.toMatch(/^actions\/upload-pages-artifact@v3(?:\.|$)/);
  }
});
