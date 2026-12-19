// Accept full-width keyboard input and properly grouped thousands. Keep
// parsing separate from grading so non-decimal JS literals are never numbers.
export function readDecimal(input: FormDataEntryValue | null): number {
  if (typeof input !== "string") return NaN;
  const text = input.normalize("NFKC").trim();
  if (
    !/^[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(
      text,
    )
  )
    return NaN;
  return Number(text.replaceAll(",", ""));
}
