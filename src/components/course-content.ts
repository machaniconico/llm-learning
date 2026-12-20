import { course } from "../domain/curriculum/course";
import type { Prompt } from "./Defence";
import type baseQuiz from "../content/quizzes/m3-attention.json";
interface LessonKey {
  id: string;
  derive: { labels: string[]; blanks: string[] };
  debug: {
    cases: {
      id: string;
      prompt: string;
      choices: string[];
      correctOptionId: string;
      why: string;
    }[];
  };
  estimate: {
    drills: {
      id: string;
      expected: number;
      unit: string;
      prompt: string;
      why: string;
    }[];
  };
  defend: Prompt;
  tabs?: string[];
}
const keys = import.meta.glob<LessonKey>("../content/ladder/*.json", {
  eager: true,
  import: "default",
});
export const lessonKey = (slug: string) =>
  keys["../content/ladder/" + slug + ".json"]!;
const quizzes = import.meta.glob<typeof baseQuiz>(
  "../content/quizzes/m*.json",
  { eager: true, import: "default" },
);
export const quizFor = (slug: string) =>
  quizzes["../content/quizzes/" + slug + ".json"]!;
export const reviewItems = course.flatMap((m) =>
  quizFor(m.slug).items.map((item) => ({ ...item, moduleId: m.id })),
);
