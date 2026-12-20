import type { useDiagramStep } from "./hooks/useDiagramStep";
export function DiagramStepper({
  step,
  labels,
  move,
}: ReturnType<typeof useDiagramStep>) {
  if (!labels.length) return null;
  return (
    <div
      className="diagram-stepper"
      role="group"
      aria-label="手順の移動（左右キー、Home、End）"
      onKeyDown={(e) => {
        if (["Home", "End", "ArrowLeft", "ArrowRight"].includes(e.key)) {
          e.preventDefault();
          move(e.key);
        }
      }}
    >
      <button
        type="button"
        aria-disabled={step === 0}
        onClick={() => move("ArrowLeft")}
      >
        前へ
      </button>
      <strong aria-live="polite" aria-atomic="true">
        {step + 1} / {labels.length}　{labels[step]}
      </strong>
      <button
        type="button"
        aria-disabled={step === labels.length - 1}
        onClick={() => move("ArrowRight")}
      >
        次へ
      </button>
    </div>
  );
}
