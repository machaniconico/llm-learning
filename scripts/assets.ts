import { build } from "esbuild";
import {
  readFileSync,
  writeFileSync,
  copyFileSync,
  mkdirSync,
  existsSync,
} from "node:fs";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { join } from "node:path";
const target = process.argv[2] ?? "dist";
const out = join(target, "runner");
mkdirSync(out, { recursive: true });
const root = "node_modules/pyodide/";
const numpy = JSON.parse(readFileSync(root + "pyodide-lock.json", "utf8"))
  .packages.numpy;
const wheel = root + numpy.file_name;
if (!existsSync(wheel))
  execFileSync("curl", [
    "-fsSL",
    "--retry",
    "2",
    "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/" + numpy.file_name,
    "-o",
    wheel,
  ]);
if (
  createHash("sha256").update(readFileSync(wheel)).digest("hex") !==
  numpy.sha256
)
  throw Error("NumPy checksum mismatch");
const files = [
  "pyodide.asm.wasm",
  "python_stdlib.zip",
  "pyodide-lock.json",
  numpy.file_name,
];
for (const file of files) copyFileSync(root + file, join(out, file));
const loader = readFileSync(root + "pyodide.js", "utf8").replace(
  /https:\/\/cdn\.jsdelivr\.net[^`]+/g,
  "./",
);
async function bundle(entry: string) {
  return (
    await build({
      entryPoints: ["runner/" + entry + ".ts"],
      bundle: true,
      minify: true,
      write: false,
      format: "iife",
      platform: "browser",
    })
  ).outputFiles[0]!.text;
}
const worker =
  loader +
  "\n" +
  readFileSync(root + "pyodide.asm.js", "utf8") +
  "\n" +
  (await bundle("python.worker"));
writeFileSync(join(out, "pyodide-worker.js"), worker);
writeFileSync(
  join(out, "assets.json"),
  JSON.stringify([...files, "pyodide-worker.js"]),
);
const bridge = await bundle("bridge");
const hash = createHash("sha256").update(bridge).digest("base64");
writeFileSync(
  join(out, "index.html"),
  readFileSync("runner/index.html", "utf8")
    .replace("sha256-BRIDGE", "sha256-" + hash)
    .replace(
      /<script>\s*\/\*BRIDGE\*\/\s*<\/script>/,
      () => "<script>" + bridge + "</script>",
    ),
);
mkdirSync(join(target, "fonts"), { recursive: true });
for (const font of ["geist", "jetbrains-mono", "space-grotesk"]) {
  const file =
    font + "-latin-" + (font === "space-grotesk" ? 600 : 400) + "-normal.woff2";
  copyFileSync(
    "node_modules/@fontsource/" + font + "/files/" + file,
    join(target, "fonts", file),
  );
}
