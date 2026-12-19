import { describe, expect, it } from "vitest";
import {
  listFiles,
  readText,
  relativeToRoot,
  stripComments,
} from "../helpers/files";

const SOURCE_EXTENSIONS = [".ts", ".tsx", ".astro", ".mjs", ".mdx", ".css"];

function scan(
  files: string[],
  pattern: RegExp,
  transform: (text: string) => string = (text) => text,
): string[] {
  const hits: string[] = [];
  for (const file of files) {
    const text = transform(readText(file));
    const match = pattern.exec(text);
    if (match) {
      hits.push(`${relativeToRoot(file)}: ${match[0]}`);
    }
  }
  return hits;
}

function allShipped(): string[] {
  return [
    ...listFiles("src", SOURCE_EXTENSIONS),
    ...listFiles("scripts", [".ts", ".py", ".mjs"]),
    ...listFiles("runner", [".ts", ".html"]),
  ];
}

function allAuthored(): string[] {
  return [
    ...allShipped(),
    ...listFiles("tests", [".ts", ".py"]).filter(
      (file) => !relativeToRoot(file).startsWith("tests/fixtures"),
    ),
  ];
}

describe("G1 prohibited patterns (no weakening, no placeholders)", () => {
  it("has no skipped, focused or pending tests anywhere", () => {
    const pattern = /\.(?:skip|only|fixme|todo)\s*\(|\b(?:xit|xdescribe|xtest)\s*\(/;
    expect(scan(allAuthored(), pattern)).toEqual([]);
  });

  it("leaves no placeholder markers in shipped code or tests", () => {
    const pattern = /\bTODO\b|\bFIXME\b|\bHACK\b/;
    expect(scan(allAuthored(), pattern)).toEqual([]);
  });

  it("never disables type checking or lint inside shipped code", () => {
    const pattern = /@ts-ignore|@ts-nocheck|eslint-disable/;
    expect(scan(allShipped(), pattern)).toEqual([]);
  });
});

describe("Anti-slop hard constraints on authored UI and lesson text", () => {
  const uiFiles = [
    ...listFiles("src/content"),
    ...listFiles("src/components"),
    ...listFiles("src/labs"),
    ...listFiles("src/pages"),
    ...listFiles("src/layouts"),
    ...listFiles("runner", [".html", ".ts"]),
  ];

  it("contains no em-dash (U+2014) in UI or lesson sources", () => {
    expect(scan(uiFiles, /\u2014|&mdash;|&#8212;|&#x2014;/i)).toEqual([]);
  });

  it("contains no emoji in UI or lesson sources", () => {
    const emoji = /[\p{Emoji_Presentation}\p{Extended_Pictographic}]|\uFE0F/u;
    const hits = scan(uiFiles, emoji, (text) =>
      text.replace(/[\u00A9\u00AE\u2122]/g, ""),
    );
    expect(hits).toEqual([]);
  });

  it("never selects Inter as a font", () => {
    const styleFiles = [
      ...listFiles("src", [".css", ".astro", ".tsx", ".ts", ".mjs"]),
      ...listFiles(".", [".mjs", ".cjs"]).filter(
        (file) => !relativeToRoot(file).includes("/"),
      ),
    ];
    expect(
      scan(styleFiles, /font-?family[^;}\n]*['"]?\bInter\b['"]?\s*[,;)'"\n]/i),
    ).toEqual([]);
    const fontFiles = listFiles("public/fonts");
    const interFont = fontFiles.filter((file) =>
      /(^|[^a-z])inter([^a-z]|$)/i.test(relativeToRoot(file)),
    );
    expect(interFont).toEqual([]);
  });

  it("uses Lucide icons rather than icon fonts or emoji glyphs", () => {
    const components = listFiles("src", [".tsx", ".astro"]);
    const usesLucide = components.some((file) =>
      /lucide(-react)?/.test(readText(file)),
    );
    expect(usesLucide).toBe(true);
  });
});

describe("Architecture boundaries", () => {
  it("keeps src/domain and src/numerics free of React, DOM and storage", () => {
    const files = [
      ...listFiles("src/domain", [".ts"]),
      ...listFiles("src/numerics", [".ts"]),
    ];
    expect(files.length).toBeGreaterThan(0);
    const importPattern =
      /from\s+["'](?:react|react-dom|dexie|astro|nanostores|@radix-ui\/[^"']*|lucide-react)(?:\/[^"']*)?["']/;
    expect(scan(files, importPattern, stripComments)).toEqual([]);
    const globalPattern =
      /\b(?:window|document|indexedDB|localStorage|sessionStorage|navigator)\b/;
    expect(scan(files, globalPattern, stripComments)).toEqual([]);
  });

  it("forbids eval and Function-constructor execution", () => {
    const pattern = /\beval\s*\(|new\s+Function\s*\(/;
    expect(scan(allShipped(), pattern, stripComments)).toEqual([]);
  });

  it("does not reimplement numerics inside components or labs", () => {
    const files = [
      ...listFiles("src/components", [".tsx", ".ts", ".astro"]),
      ...listFiles("src/labs", [".tsx", ".ts"]),
    ];
    const pattern =
      /Math\.exp\s*\(|function\s+(?:softmax|matmul|scaledDotProduct\w*|applyRope)\b|const\s+(?:softmax|matmul|applyRope)\s*=/i;
    expect(scan(files, pattern, stripComments)).toEqual([]);
  });

  it("makes the attention lab consume src/numerics or src/runtime", () => {
    const lab = listFiles("src/labs/attention", [".tsx"]).find((file) =>
      file.endsWith("AttentionRoPELab.tsx"),
    );
    expect(lab).toBeDefined();
    expect(readText(lab as string)).toMatch(/(?:numerics|runtime)\//);
  });

  it("adds no 3D or graphics dependency", () => {
    const projection = listFiles("src/numerics", [".ts"]).find((file) =>
      file.endsWith("projection.ts"),
    );
    expect(projection).toBeDefined();
    const sources = listFiles("src", [".ts", ".tsx", ".astro"]);
    const banned =
      /from\s+["'](?:three|@react-three\/[^"']+|@babylonjs\/[^"']+|babylonjs|regl|gl-matrix|ogl|pixi\.js|d3-3d)(?:\/[^"']*)?["']/;
    expect(scan(sources, banned)).toEqual([]);
  });

  it("makes no runtime image-generation or model API calls", () => {
    const pattern =
      /api\.openai\.com|generativelanguage\.googleapis\.com|api\.anthropic\.com|images\/generations/;
    expect(scan(allShipped(), pattern)).toEqual([]);
  });
});

describe("Base path discipline (GitHub Pages project site)", () => {
  it("never hard-codes root-absolute asset or link paths in sources", () => {
    const files = listFiles("src", [".astro", ".tsx", ".ts", ".mdx", ".css"]);
    const attr = /\b(?:href|src|action|poster)\s*=\s*["']\/(?!\/)/;
    expect(scan(files, attr, stripComments)).toEqual([]);
    const literal = /["'`]\/(?:fixtures|runner|fonts|figures|learn|review|reference|progress)\b/;
    expect(scan(files, literal, stripComments)).toEqual([]);
    const cssUrl = /url\(\s*["']?\/(?!\/)/;
    expect(scan(files, cssUrl)).toEqual([]);
  });

  it("resolves URLs through import.meta.env.BASE_URL", () => {
    const files = listFiles("src", [".astro", ".tsx", ".ts"]);
    expect(
      files.some((file) => readText(file).includes("import.meta.env.BASE_URL")),
    ).toBe(true);
  });
});
