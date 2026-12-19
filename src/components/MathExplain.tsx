import { Fragment } from "react";

export interface Explanation {
  purpose: string;
  steps: string;
  kind: string;
  inputs: string;
  result: string;
  example: string;
}

// One marker per scalar, in the order returned by the numerical routines.
export function resultValues(result: string) {
  const values: number[] = [];
  JSON.parse(result, (_key, value: unknown) => {
    if (typeof value === "number") values.push(value);
    return value;
  });
  return values;
}

export default function MathExplain({
  purpose,
  steps,
  kind,
  inputs,
  result,
  example,
}: Explanation) {
  const values = resultValues(result);
  return (
    <>
      <p data-testid="math-purpose">{purpose}</p>
      <ol data-testid="math-steps">
        {steps.split("|").map((step, i) => (
          <li key={i}>{step}</li>
        ))}
      </ol>
      <p
        className="worked-example"
        data-testid="math-example"
        data-example-kind={kind}
        data-example-inputs={inputs}
        data-example-result={result}
      >
        <strong>計算例</strong>　
        {example.split("@").map((part, i) => (
          <Fragment key={i}>
            {part}
            {i < values.length && (
              <strong data-testid="math-example-value" data-value={values[i]}>
                {Number(values[i]!.toPrecision(6))}
              </strong>
            )}
          </Fragment>
        ))}
      </p>
    </>
  );
}
