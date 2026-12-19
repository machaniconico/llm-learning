import { useState } from "react";
import "./labs.css";

type Spec = {
  label: string;
  initial: number;
  min?: number;
  max?: number;
  integer?: boolean;
  positive?: boolean;
};
export function useFields<K extends string>(
  prefix: string,
  specs: Record<K, Spec>,
  changed?: (key: K, value: number) => void,
) {
  const keys = Object.keys(specs) as K[];
  const [inputs, set] = useState(
    () =>
      Object.fromEntries(
        keys.map((key) => [key, String(specs[key].initial)]),
      ) as Record<K, string>,
  );
  const values = Object.fromEntries(
    keys.map((key) => [key, inputs[key] === "" ? NaN : Number(inputs[key])]),
  ) as Record<K, number>;
  function valid(key: K, x: number) {
    const {
      min = 1,
      max = Number.MAX_SAFE_INTEGER,
      integer = true,
    } = specs[key];
    return (
      Number.isFinite(x) &&
      x >= min &&
      (!specs[key].positive || x > 0) &&
      x <= max &&
      (!integer || Number.isSafeInteger(x))
    );
  }
  const fields = (
    <div
      className={
        prefix === "scaling" ? "lab-fields budget-fields" : "lab-fields"
      }
    >
      {keys.map((key) => {
        const { label, min = 1, max, integer = true } = specs[key],
          id = prefix + "-" + key;
        const invalid = !valid(key, values[key]);
        return (
          <div key={id}>
            <label htmlFor={id}>{label}</label>
            <input
              id={id}
              type="number"
              min={min}
              max={max}
              step={integer ? 1 : "any"}
              data-testid={id}
              value={inputs[key]}
              aria-invalid={invalid}
              aria-describedby={invalid ? id + "-hint" : undefined}
              onChange={(event) => {
                const { value, valueAsNumber } = event.currentTarget;
                set({ ...inputs, [key]: value });
                if (valid(key, valueAsNumber)) changed?.(key, valueAsNumber);
              }}
            />
            {invalid && (
              <small id={id + "-hint"} role="alert">
                {specs[key].positive ? "0より大きく" : min + "以上"}
                {(max ?? Number.MAX_SAFE_INTEGER) + "以下"}の
                {integer ? "整数" : "数値"}を入力してください。
              </small>
            )}
          </div>
        );
      })}
    </div>
  );
  return { fields, values, valid: keys.every((k) => valid(k, values[k])) };
}
export const format = (x: number) =>
  x.toLocaleString("ja-JP", { maximumFractionDigits: 0 });
export const brief = (x: number) => Number(x.toPrecision(4)).toString();
