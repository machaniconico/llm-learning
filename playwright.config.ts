import { defineConfig } from "@playwright/test";
const port = Number(process.env.PLAYWRIGHT_PORT ?? 4535);
const baseURL = `http://127.0.0.1:${port}/llm-learning/`;
export default defineConfig({
  testDir: "tests/e2e",
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    { name: "firefox", use: { browserName: "firefox" } },
  ],
  workers: process.env.CI ? 1 : 3,
  retries: process.env.CI ? 1 : 0,
  timeout: 90000,
  expect: { timeout: 10000 },
  reporter: [["list"], ["html", { open: "never" }]],
  use: { baseURL, trace: "retain-on-failure" },
  webServer: {
    env: { PLAYWRIGHT_PORT: String(port) },
    command: "pnpm exec tsx scripts/serve.ts",
    wait: { stdout: /Serving dist/ },
  },
});
