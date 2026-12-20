import { useState } from "react";
import { diagramMeta } from "../../../content/diagrams/catalog";
import { clipGlobalNorm } from "../../../numerics/optimizer";
import { lessonValue } from "../../../numerics/lesson-math";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramRange } from "../DiagramRange";
import { VectorPlane } from "../primitives/VectorPlane";
import { useDiagramFocus } from "../hooks/useDiagramFocus";

const meta = diagramMeta("M5-01");
export default function GradientClip() {
  const [x, setX] = useState(3),
    [y, setY] = useState(4),
    [max, setMax] = useState(2.5);
  const g = [x, y];
  const norm = lessonValue("norm", { g, max });
  const cx = lessonValue("clip", { g, max });
  const cy = clipGlobalNorm([Float64Array.from(g)], max).grads[0]![1]!;
  const [mathId, setMathId] = useState("norm");
  const focus = useDiagramFocus({ diagramId: meta.id, mathId });
  return (
    <DiagramFrame
      meta={meta}
      plotted={[x, y, norm, max, cx, cy]}
      legend={[
        { style: "dotted", label: "元の勾配" },
        { style: "dashed", label: "上限円" },
        { style: "solid", label: "適用後" },
      ]}
      controls={
        <div {...focus}>
          <div className="diagram-inputs" onFocus={() => setMathId("norm")}>
            <DiagramRange
              label="横成分 x"
              value={x}
              min={-4}
              max={4}
              onChange={setX}
            />
            <DiagramRange
              label="縦成分 y"
              value={y}
              min={-4}
              max={4}
              onChange={setY}
            />
          </div>
          <div className="diagram-inputs" onFocus={() => setMathId("clip")}>
            <DiagramRange
              label="上限 c"
              value={max}
              min={0.5}
              max={6}
              step={0.5}
              onChange={setMax}
            />
          </div>
        </div>
      }
      caption={
        norm > max ? (
          <>
            両成分を同じ {(max / norm).toFixed(3)}{" "}
            倍にすると、向きを保ったまま矢印の先が円周に届きます。
          </>
        ) : norm === 0 ? (
          "勾配がゼロなので矢印はありません。"
        ) : (
          "長さが上限以下なので、2本の矢印は重なります。"
        )
      }
    >
      <VectorPlane
        id={meta.id}
        extent={6}
        vectors={[
          { x, y, style: "dotted" },
          { x: cx, y: cy, style: "solid" },
        ]}
        limit={max}
      />
      <div className="diagram-result" aria-live="polite">
        <span>
          ({x}, {y}) → ({+cx.toFixed(3)}, {+cy.toFixed(3)})
        </span>
        <b>
          長さ {+norm.toFixed(3)} → {+Math.hypot(cx, cy).toFixed(3)}
        </b>
      </div>
    </DiagramFrame>
  );
}
