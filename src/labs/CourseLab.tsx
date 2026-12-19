import { Suspense, lazy, type ComponentType } from "react";
import { fromSlug } from "../domain/curriculum/course";
export interface LabProps {
  slug: string;
}
const modules = import.meta.glob<{ default: ComponentType<LabProps> }>([
  "./*Lab.tsx",
  "!./CourseLab.tsx",
]);
const names = [
  "AutogradGraphLab",
  "BpeStepperLab",
  null,
  "ShapeAndParamLab",
  "BugZooLab",
  "SamplingKvLab",
  "ScalingBudgetLab",
  "EvalStatsLab",
];
const registry = names.map((name) => {
  const loader = modules["./" + name + ".tsx"];
  return loader ? lazy(loader) : null;
});
export default function CourseLab({ slug }: LabProps) {
  const Lab = registry[fromSlug(slug).number - 1];
  if (!Lab) throw Error("未登録の実験 " + slug);
  return (
    <Suspense fallback={<p role="status">実験室を準備しています。</p>}>
      <Lab slug={slug} />
    </Suspense>
  );
}
