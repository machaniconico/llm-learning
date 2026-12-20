import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import {
  adamwStep,
  createAdamWState,
  learningRate,
} from "../../../numerics/optimizer";
import { DiagramDataTable } from "../DiagramDataTable";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { DiagramStepper } from "../DiagramStepper";
import { FlowGraph } from "../primitives/FlowGraph";
import { useDiagramStep } from "../hooks/useDiagramStep";
import { useDiagramFocus } from "../hooks/useDiagramFocus";
const meta = diagramMeta("M5-02");
const gradients = [2, 1, -1, -2, 1, 2, -1, 1];
const config = {
  peakLr: 0.1,
  warmupSteps: 4,
  totalSteps: gradients.length,
  minLr: 0.01,
};
const hyper = { beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 0.1 };
export function adamWExample(t: number) {
  let state = createAdamWState(1),
    weight = 1;
  return gradients
    .slice(0, t)
    .map((g, i) => {
      const lr = learningRate(i + 1, config);
      const result = adamwStep(
        Float64Array.of(weight),
        Float64Array.of(g),
        state,
        { ...hyper, lr },
      );
      const before = weight;
      state = result.state;
      weight = result.params[0]!;
      return {
        before,
        g,
        lr,
        state,
        decayed: before - lr * hyper.weightDecay * before,
        weight,
      };
    })
    .at(-1)!;
}
export default function AdamWUpdate() {
  const [t, setT] = useState(2);
  const { before, g, lr, state, decayed, weight } = adamWExample(t);
  const m = state.m[0]!,
    v = state.v[0]!;
  const steps = useDiagramStep(["勾配", "移動平均", "重み減衰", "更新"]);
  const focus = useDiagramFocus({ diagramId: meta.id, mathId: "warmup" });
  const captions = [
    "重み1、移動平均0から始めます。各回の勾配は順に " +
      gradients.join("、") +
      " とします。",
    "勾配の平均 m は前回の値を90%、二乗平均 v は99.9%残して更新します。",
    "元の重みに学習率と減衰率0.1を掛けた分だけ引きます。m と v は変わりません。",
    "m と v をそれぞれ 1 − βᵗ で割って偏りを補正し、減衰後の重みから更新量を引きます。",
  ];
  const fmt = (n: number) => n.toFixed(4);
  return (
    <DiagramFrame
      meta={meta}
      plotted={[before, g, lr, m, v, decayed, weight]}
      legend={[
        { style: "solid", label: "勾配と平均" },
        { style: "dashed", label: "重みの経路" },
      ]}
      controls={
        <>
          <DiagramStepper {...steps} />
          <div className="diagram-inputs" {...focus}>
            <DiagramRange
              label="更新回 t"
              min={1}
              max={gradients.length}
              value={t}
              onChange={setT}
            />
          </div>
        </>
      }
      caption={captions[steps.step]}
      dataTable={
        <DiagramDataTable
          title="更新の内訳"
          headers={["項目", "値"]}
          rows={[
            ["勾配", g],
            ["一次 m", fmt(m)],
            ["二次 v", fmt(v)],
            ["元の重み", fmt(before)],
            ["減衰後", fmt(decayed)],
            ["更新後", fmt(weight)],
          ]}
        />
      }
    >
      <div className="diagram-result">
        第 {t} 回<b>η = {fmt(lr)}</b>
      </div>
      <FlowGraph
        id={meta.id}
        viewBox="0 0 332 216"
        nodes={[
          {
            x: 52,
            y: 34,
            label: "勾配 g",
            detail: String(g),
            active: steps.step === 0,
          },
          {
            x: 166,
            y: 34,
            label: "一次 m",
            detail: fmt(m),
            active: steps.step === 1,
          },
          {
            x: 166,
            y: 108,
            label: "二次 v",
            detail: fmt(v),
            active: steps.step === 1,
          },
          { x: 52, y: 182, label: "重み", detail: fmt(before) },
          {
            x: 166,
            y: 182,
            label: "減衰後",
            detail: fmt(decayed),
            active: steps.step === 2,
          },
          {
            x: 280,
            y: 182,
            label: "更新後",
            detail: fmt(weight),
            active: steps.step === 3,
          },
        ]}
        edges={[
          { path: "M90 34H128", style: "solid" },
          { path: "M52 58V108H128", style: "solid" },
          { path: "M204 34H294V158", style: "solid" },
          { path: "M204 108H266V158", style: "solid" },
          { path: "M90 182H128", style: "dashed" },
          { path: "M204 182H242", style: "dashed" },
        ]}
      />
      <div className="diagram-result" aria-live="polite">
        {["今回の勾配", "移動平均", "減衰分", "勾配による更新量"][steps.step]}
        <b>
          {
            [
              g,
              fmt(m) + " / " + fmt(v),
              fmt(before - decayed),
              fmt(decayed - weight),
            ][steps.step]
          }
        </b>
      </div>
    </DiagramFrame>
  );
}
