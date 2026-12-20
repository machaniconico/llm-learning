import { diagramMeta } from "../../../content/diagrams/catalog";
import { inspectGpt } from "../../../numerics/lab-gpt";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDefs } from "../DiagramDefs";
import { strokes } from "../types";

const meta = diagramMeta("M4-01");
const config = { B: 1, T: 3, d: 8, h: 2, L: 2, V: 256 };
const { shapes } = inspectGpt(config, true);
const shape = (name: string) =>
  shapes.find((s) => s.name === name)!.shape.join("×");
export default function GptFlow() {
  return (
    <DiagramFrame
      meta={meta}
      legend={[
        { style: "solid", label: "残差の本線" },
        { style: "dashed", label: "変換経路" },
      ]}
      caption={
        <>
          単語と位置の埋め込みを足し、同じ構造を {config.L}{" "}
          層通します。各層で正規化（LN）と多頭注意（MHA）、次に LN と MLP
          を通った修正分を足します。最後に各位置で {config.V}{" "}
          語分の点数を出します。
        </>
      }
    >
      <svg
        viewBox="0 0 332 358"
        role="img"
        aria-label="Token ID、埋め込み、残差ブロック2層、最終正規化、出力射影の順に上から下へ読む図"
      >
        <DiagramDefs id={meta.id} />
        <rect
          x="9"
          y="84"
          width="314"
          height="192"
          rx="6"
          stroke="var(--color-border-strong)"
          fill="var(--color-recessed)"
        />
        <text x="310" y="105" textAnchor="end">
          × {config.L} 層
        </text>
        <path
          d="M43 27V46M43 72V282M43 308V326"
          strokeWidth="4"
          {...strokes.solid}
          markerEnd="url(#M4-01-solid)"
        />
        {["MHA", "MLP"].map((label, i) => (
          <g key={label} transform={`translate(0 ${108 + i * 83})`}>
            <path
              d="M43 0H200V52H59"
              fill="none"
              {...strokes.dashed}
              strokeWidth="2"
              markerEnd="url(#M4-01-dashed)"
            />
            <circle cx="43" r="5" fill={strokes.solid.stroke} />
            {["LN", label].map((op, n) => (
              <g key={op} transform={`translate(${110 + n * 90} 0)`}>
                <rect
                  x="-30"
                  y="-16"
                  width="60"
                  height="32"
                  rx="4"
                  fill="var(--color-diagram-stage)"
                  stroke="var(--color-key)"
                />
                <text textAnchor="middle" y="5">
                  {op}
                </text>
              </g>
            ))}
            <circle
              cx="43"
              cy="52"
              r="15"
              fill="var(--color-diagram-stage)"
              strokeWidth="2"
              {...strokes.solid}
            />
            <text x="43" y="59" textAnchor="middle" fontSize="22">
              +
            </text>
            <text x="310" y="57" textAnchor="end">
              {shape("resid" + (i + 1))}
            </text>
          </g>
        ))}
        {["Token ID", "単語 ＋ 位置", "最終 LN", "Logits"].map((label, i) => (
          <g key={label} transform={`translate(0 ${[16, 59, 295, 341][i]})`}>
            <rect
              x="12"
              y="-14"
              width="143"
              height="28"
              rx="4"
              fill="var(--color-recessed)"
              stroke="var(--color-ink-muted)"
            />
            <text x="83" y="5" textAnchor="middle">
              {label}
            </text>
            <text x="310" y="5" textAnchor="end">
              {shape(["tokens", "x0", "ln_f", "logits"][i]!)}
            </text>
          </g>
        ))}
      </svg>
    </DiagramFrame>
  );
}
