import ts from "typescript-eslint";
export default ts.config({
  files: ["**/*.{ts,tsx}"],
  languageOptions: { parser: ts.parser },
  rules: {
    "no-debugger": "error",
    "no-unreachable": "error",
    "no-constant-binary-expression": "error",
    "no-unsafe-finally": "error",
    "no-dupe-keys": "error",
    "no-fallthrough": "error",
    "no-unsafe-negation": "error",
    "no-self-assign": "error",
    "no-eval": "error",
    eqeqeq: ["error", "smart"],
    "@typescript-eslint/no-unused-vars": ["error", { argsIgnorePattern: "^_" }],
  },
  plugins: { "@typescript-eslint": ts.plugin },
});
