import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";
import react from "@astrojs/react";
import math from "remark-math";
import katex from "rehype-katex";
import sirv from "sirv";
import tailwind from "tailwindcss";
const base = process.env.PUBLIC_BASE_PATH ?? "/llm-learning";
export default defineConfig({
  site: "https://machaniconico.github.io",
  base,
  integrations: [react(), mdx()],
  markdown: { remarkPlugins: [math], rehypePlugins: [katex] },
  vite: {
    server: {
      watch: {
        usePolling: Boolean(process.env.WSL_DISTRO_NAME),
        interval: 800,
        ignored: [
          "**/.omc/**",
          "**/.goal-loop/**",
          "**/studio/**",
          "**/test-results/**",
          "**/playwright-report/**",
        ],
      },
    },
    plugins: [
      {
        name: "local-python-assets",
        apply: "serve",
        configureServer(server) {
          const mount = "/runner";
          server.middlewares.use(
            mount,
            sirv("node_modules/.cache/llm-learning/runner", { dev: true }),
          );
        },
      },
    ],
    css: {
      postcss: {
        plugins: [tailwind({ content: ["./src/**/*.{astro,tsx,mdx}"] })],
      },
    },
  },
});
