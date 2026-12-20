import { diagramCatalog } from "../../../content/diagrams/catalog";
import { reuseGraph, traceGraph } from "../../../numerics/autograd";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDataTable } from "../DiagramDataTable";
import { DiagramStepper } from "../DiagramStepper";
import { useDiagramStep } from "../hooks/useDiagramStep";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
import { FlowGraph } from "../primitives/FlowGraph";

const [, meta] = diagramCatalog;
const { values, grads, edges } = traceGraph(reuseGraph, [3]);
const labels = [
  "順伝播",
  "出力勾配",
  "積へ戻す",
  "帯から戻す",
  "積の左側",
  "積の右側",
  "勾配の合流",
];
// The paths follow the operands in the same order as the backward trace.
const routes = [
  { path: "M199 98H234", x: 216, y: 85, style: "solid" },
  { path: "M55 74C55 5 272 5 272 74", x: 164, y: 15, style: "dashed" },
  { path: "M93 98H123", x: 108, y: 85, style: "solid" },
  { path: "M55 122C55 183 161 183 161 122", x: 108, y: 187, style: "dotted" },
] as const;
const names = ["和 → 積", "和 → a", "積 → 左の a", "積 → 右の a"];
export default function AutogradTrace() {
  const player = useDiagramStep(labels);
  const { step } = player;
  const focus = useDiagramFocus({
    diagramId: meta.id,
    mathId: step ? "reuse-gradient" : "reuse-value",
    step: step === 3 ? 1 : step === 4 || step === 5 ? 0 : undefined,
    notationId: "grad",
  });
  const history = edges.slice(0, Math.max(0, step - 1));
  const current = history.at(-1);
  const total = history.filter((e) => e.to === 0).map((e) => e.contribution);
  const final = step === labels.length - 1;
  const nodes = ["a", "a²", "f"].map((name, i) => {
    const grad =
      i === reuseGraph.output && step
        ? grads[i]
        : history.findLast((e) => e.to === i)?.after;
    return {
      x: [55, 161, 272][i]!,
      y: 98,
      label: name + " = " + values[i],
      detail: grad === undefined ? undefined : "g = " + grad,
      active: final ? i === 0 : i === (current?.to ?? 2),
    };
  });
  const caption = final
    ? "同じ a に戻った寄与を足すと、勾配は " +
      total.join(" ＋ ") +
      " ＝ " +
      grads[0] +
      " です。"
    : current
      ? names[step - 2] +
        " の寄与は " +
        current.contribution +
        "。この点の勾配は " +
        current.before +
        " ＋ " +
        current.contribution +
        " ＝ " +
        current.after +
        " です。"
      : step
        ? "出力を出力自身で微分すると 1 です。ここから矢印を逆にたどります。"
        : "a = 3 のとき、3 × 3 = 9 に同じ 3 を足すと 12 になります。";
  return (
    <DiagramFrame
      meta={meta}
      plotted={[
        ...values,
        ...(step ? [grads[reuseGraph.output]!] : []),
        ...history.flatMap((e) => [e.contribution, e.after]),
      ]}
      legend={[
        { style: "solid", label: "積と左の a" },
        { style: "dotted", label: "右の a" },
        { style: "dashed", label: "帯の a" },
      ]}
      controls={
        <div {...focus}>
          <DiagramStepper {...player} />
        </div>
      }
      caption={<span aria-live="polite">{caption}</span>}
      dataTable={
        <DiagramDataTable
          title="逆伝播の加算履歴"
          headers={["経路", "寄与", "加算前", "加算後"]}
          rows={history.map((e, i) => [
            names[i]!,
            e.contribution,
            e.before,
            e.after,
          ])}
        />
      }
    >
      <FlowGraph
        id={meta.id}
        viewBox="0 0 328 196"
        nodes={nodes}
        edges={routes.map(({ path, x, y, style }, i) => ({
          path,
          style,
          reverse: step > 0,
          pending: step > 0 && i >= history.length,
          annotation: history[i]
            ? { x, y, text: "+" + history[i].contribution }
            : undefined,
        }))}
      />
    </DiagramFrame>
  );
}
