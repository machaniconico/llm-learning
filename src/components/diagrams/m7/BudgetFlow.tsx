import { diagramMeta } from "../../../content/diagrams/catalog";
import { DiagramFrame } from "../DiagramFrame";
import { FlowGraph } from "../primitives/FlowGraph";
import { baseline, example } from "./budget";
const meta = diagramMeta("M7-01");
export default function BudgetFlow() {
  return (
    <DiagramFrame
      meta={meta}
      legend={[
        { style: "solid", label: "演算量から時間へ" },
        { style: "dashed", label: "延べ時間から費用へ" },
      ]}
      caption={
        <>
          重み {example.params / 1e8} 億個、{example.tokens / 1e8}{" "}
          億トークンで約 {baseline.flops.toExponential(2)} FLOPs。1台{" "}
          {example["peak-tflops"]} TFLOPS の {example.utilization}% を使うと延べ{" "}
          {baseline.gpuHours} GPU 時間です。台数で割るのは実時間だけです。
        </>
      }
    >
      <FlowGraph
        id={meta.id}
        viewBox="0 0 328 246"
        nodes={[
          {
            x: 62,
            y: 30,
            label: "重み N",
            detail: example.params / 1e8 + "億個",
          },
          {
            x: 266,
            y: 30,
            label: "トークン",
            detail: "D=" + example.tokens / 1e8 + "億",
          },
          { x: 164, y: 90, label: "6ND", detail: "FLOPs" },
          {
            x: 164,
            y: 158,
            label: "延べ GPU",
            detail: baseline.gpuHours + " 時間",
            active: true,
          },
          {
            x: 62,
            y: 216,
            label: "実時間",
            detail: baseline.wallClockHours + " 時間",
          },
          { x: 266, y: 216, label: "費用", detail: baseline.costUsd + " USD" },
        ]}
        edges={[
          { path: "M62 54V90H126", style: "solid" },
          { path: "M266 54V90H202", style: "solid" },
          { path: "M164 114V134", style: "solid" },
          {
            path: "M126 158H62V192",
            style: "solid",
            annotation: { x: 83, y: 147, text: "÷ " + example.gpus + "台" },
          },
          {
            path: "M202 158H266V192",
            style: "dashed",
            annotation: { x: 257, y: 147, text: "× $" + example.price + "/h" },
          },
        ]}
      />
    </DiagramFrame>
  );
}
