import { useState } from "react";
import { waveMeta } from "../../../content/diagrams/wave1";
import { DiagramFrame } from "../DiagramFrame";
import { strokes } from "../types";

const branches = [
  [
    "初回 NaN・発散",
    "M4 40L20 32 32 6M42 6l10 10m0-10L42 16",
    "入力の非有限値や低精度演算の範囲超過",
    "更新前の入力から各層の activation RMS と logit max を順に記録。最初の非有限値を特定し、同じバッチを高精度で再実行する。",
  ],
  [
    "急上昇後に振動",
    "M4 38L23 42 38 5 52 38 66 13 80 37 94 12 110 32",
    "外れ値バッチや過大な更新",
    "クリップ前の grad norm と層別の ‖ΔW‖/‖W‖ を学習率と重ねる。急変が同じバッチで再現するか確認する。",
  ],
  [
    "平坦停滞",
    "M4 22L23 23 38 21 52 23 66 21 80 23 94 22 110 22",
    "勾配の切断や重み更新の停止",
    "grad norm がゼロなら計算グラフを、非ゼロで ‖ΔW‖/‖W‖ がゼロなら更新対象と精度を調べる。",
  ],
  [
    "訓練↓ 検証↑",
    "M4 7Q35 31 110 43",
    "過適合や検証分布のずれ",
    "評価モードと損失の分母をそろえ、固定標本の分野別損失と logit max を比較。分割の重複も点検する。",
  ],
] as const;
export default function DiagnosticTree() {
  const [index, select] = useState(0);
  const [name, , cause, check] = branches[index]!;
  return (
    <DiagramFrame
      meta={waveMeta(5, "triage", "損失の波形から次の計測を選ぶ")}
      legend={[
        { style: "solid", label: "訓練損失" },
        { style: "dashed", label: "検証損失（「訓練↓ 検証↑」のみ）" },
      ]}
      caption="横は更新ステップ、縦は損失の模式図。× は非有限値。RMS = √mean(x²)、grad norm は全勾配の L2。更新比は同じ層の更新前の重みを分母とし、ゼロなら絶対量で記録します。"
    >
      <div className="wave-tree">
        {branches.map(([label, path], i) => (
          <div key={label}>
            <svg viewBox="0 0 32 64" aria-hidden="true">
              <path
                d={`M6 ${i === 0 ? 32 : 0}V${i === 3 ? 32 : 64}M6 32H32`}
                fill="none"
                strokeWidth="2"
                {...(index === i ? strokes.solid : strokes.dotted)}
              />
            </svg>
            <button
              type="button"
              aria-pressed={i === index}
              onClick={() => select(i)}
            >
              {label}
              <svg
                viewBox="0 0 114 48"
                aria-hidden="true"
                fill="none"
                strokeWidth="3"
              >
                <path d={path} {...strokes.solid} />
                {i === 3 && <path d="M4 7Q40 44 110 5" {...strokes.dashed} />}
              </svg>
            </button>
          </div>
        ))}
      </div>
      <div className="wave-readout" aria-live="polite">
        <strong>
          {name} → {cause}
        </strong>
        {check}
      </div>
    </DiagramFrame>
  );
}
