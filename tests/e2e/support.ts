import AxeBuilder from "@axe-core/playwright";
import { expect, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import path from "node:path";

export const M3_PATH = "learn/m3-attention";
export const PAGES = [
  { slug: "home", path: "" },
  { slug: "m3", path: M3_PATH },
  { slug: "review", path: "review" },
  { slug: "reference", path: "reference" },
  { slug: "progress", path: "progress" },
] as const;

export const BASE_PATH = "/llm-learning/";

export interface Exercise {
  id: string;
  starterCode: string;
  referenceSolution: string;
  hiddenTests: string;
  mutants: { id: string; description: string; code: string }[];
}

export interface QuizFile {
  items: {
    id: string;
    choices: { id: string; text: string }[];
    correctChoiceId: string;
  }[];
}

function readJson<T>(...parts: string[]): T {
  return JSON.parse(readFileSync(path.join(process.cwd(), ...parts), "utf8")) as T;
}

export function loadExercise(): Exercise {
  return readJson<Exercise>("src", "content", "exercises", "m3-attention.json");
}

export function loadQuiz(): QuizFile {
  return readJson<QuizFile>("src", "content", "quizzes", "m3-attention.json");
}

export async function useTheme(page: Page, theme: "light" | "dark") {
  await page.addInitScript((value) => {
    window.localStorage.setItem("llm-learning:theme", value);
  }, theme);
}

export function watchExternalRequests(page: Page, origin: string): string[] {
  const external: string[] = [];
  page.context().on("request", (request) => {
    const url = request.url();
    if (url.startsWith("data:") || url.startsWith("blob:") || url === "about:blank") {
      return;
    }
    if (new URL(url).origin !== origin) {
      external.push(url);
    }
  });
  return external;
}

export function originOf(baseURL: string | undefined): string {
  return new URL(baseURL ?? "http://127.0.0.1:4321/llm-learning/").origin;
}

/** Text a reader can see plus every attribute value, scripts and styles removed. */
export async function collectVisibleStrings(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const clone = document.documentElement.cloneNode(true) as HTMLElement;
    clone.querySelectorAll("script, style").forEach((node) => node.remove());
    const strings: string[] = [clone.textContent ?? ""];
    clone.querySelectorAll("*").forEach((element) => {
      for (const attribute of Array.from(element.attributes)) {
        strings.push(attribute.value);
      }
    });
    strings.push(document.title);
    return strings;
  });
}

export const EM_DASH = /\u2014|&mdash;|&#8212;|&#x2014;/i;
export const EMOJI = /[\p{Emoji_Presentation}\p{Extended_Pictographic}]|\uFE0F/u;

export function findEmoji(strings: string[]): string[] {
  const hits: string[] = [];
  for (const text of strings) {
    const cleaned = text.replace(/[\u00A9\u00AE\u2122]/g, "");
    const match = EMOJI.exec(cleaned);
    if (match) {
      hits.push(match[0]);
    }
  }
  return hits;
}

export async function blockingAxeViolations(
  page: Page,
  include?: string,
): Promise<string[]> {
  let builder = new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa"]);
  if (include) {
    builder = builder.include(include);
  }
  const results = await builder.analyze();
  return results.violations
    .filter((v) => v.impact === "critical" || v.impact === "serious")
    .map((v) => `${v.id} (${v.impact}): ${v.nodes.length} nodes`);
}

export async function pasteIntoEditor(page: Page, code: string) {
  const content = page.getByTestId("python-editor").locator(".cm-content");
  await content.click();
  await page.keyboard.press("Control+A");
  await content.evaluate((element, text) => {
    const data = new DataTransfer();
    data.setData("text/plain", text);
    const event = new ClipboardEvent("paste", {
      clipboardData: data,
      bubbles: true,
      cancelable: true,
    });
    // Firefox drops the constructor's clipboardData, so the paste arrives empty.
    Object.defineProperty(event, "clipboardData", { value: data });
    element.dispatchEvent(event);
  }, code);
}

export async function runPython(page: Page, code: string, button = "python-run") {
  await pasteIntoEditor(page, code);
  await page.getByTestId(button).click();
}

export async function expectStatus(
  page: Page,
  status: string,
  timeout = 30_000,
) {
  await expect(page.getByTestId("python-status")).toHaveAttribute(
    "data-status",
    status,
    { timeout },
  );
}

export async function openExercise(page: Page) {
  await page.goto(M3_PATH);
  await page.getByTestId("python-exercise").scrollIntoViewIfNeeded();
  await expect(page.getByTestId("python-editor").locator(".cm-content")).toBeVisible({
    timeout: 30_000,
  });
}

export async function readStore(
  page: Page,
  store: string,
): Promise<Record<string, unknown>[]> {
  return page.evaluate(
    (name) =>
      new Promise<Record<string, unknown>[]>((resolve, reject) => {
        const open = indexedDB.open("llm-learning");
        open.onerror = () => reject(open.error);
        open.onsuccess = () => {
          const db = open.result;
          if (!db.objectStoreNames.contains(name)) {
            db.close();
            reject(new Error(`missing store ${name}`));
            return;
          }
          const request = db.transaction(name, "readonly").objectStore(name).getAll();
          request.onerror = () => reject(request.error);
          request.onsuccess = () => {
            db.close();
            resolve(request.result as Record<string, unknown>[]);
          };
        };
      }),
    store,
  );
}

export async function storeNames(page: Page): Promise<string[]> {
  return page.evaluate(
    () =>
      new Promise<string[]>((resolve, reject) => {
        const open = indexedDB.open("llm-learning");
        open.onerror = () => reject(open.error);
        open.onsuccess = () => {
          const names = Array.from(open.result.objectStoreNames);
          open.result.close();
          resolve(names);
        };
      }),
  );
}

export async function completeDerive(page: Page) {
  await page.getByTestId("derive-blank-1").fill("d_k");
  await page.getByTestId("derive-blank-2").fill("sqrt(d_k)");
  await page.getByTestId("derive-check").click();
  await expect(page.getByTestId("derive-result")).toHaveAttribute("data-correct", "true");
}
