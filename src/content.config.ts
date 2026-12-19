import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { moduleManifestSchema } from "./domain/curriculum/manifest";
export const collections = {
  modules: defineCollection({
    loader: glob({ base: "./src/content/modules", pattern: "m[1-8]-*.mdx" }),
    schema: moduleManifestSchema,
  }),
};
