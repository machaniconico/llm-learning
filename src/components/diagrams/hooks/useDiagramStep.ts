import { useState } from "react";

export function stepByKey(step: number, count: number, key: string) {
  const last = Math.max(0, count - 1);
  switch (key) {
    case "ArrowLeft":
      return Math.max(0, step - 1);
    case "ArrowRight":
      return Math.min(last, step + 1);
    case "Home":
      return 0;
    case "End":
      return last;
    default:
      return step;
  }
}

export function useDiagramStep(labels: readonly string[]) {
  const [step, setStep] = useState(0);
  const index = Math.min(step, Math.max(0, labels.length - 1));
  return {
    step: index,
    labels,
    move: (key: string) => setStep(stepByKey(index, labels.length, key)),
  };
}
