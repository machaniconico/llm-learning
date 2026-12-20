import { useState } from "react";
import { useStore } from "@nanostores/react";
import { course } from "../../../domain/curriculum/course";
import { pathFor } from "../../../paths";
import { applyTrackToUrl } from "../../../curriculum/tracks";
import { $track } from "../../../stores/learning-store";
import { DiagramFrame } from "../DiagramFrame";
import { DiagramDefs } from "../DiagramDefs";
import { strokes } from "../types";

const nodes = [
  [
    "入力テキスト",
    "文字列 → UTF-8 [L]",
    "L = |UTF-8(s)|",
    "L バイトの読み書きは O(L)。文字数とバイト長を分ける。",
    [2],
  ],
  [
    "M2　BPE",
    "[L] → token ID [T]",
    "V = 256 + 結合規則数",
    "この教材の実装は R 規則を順に走査し最悪 O(RL)。バッチ化で [B,T] にそろえる。",
    [2],
  ],
  [
    "M3・M4　Embedding → Attention → GPT Block",
    "[B,T] → [B,T,d] → logits [B,T,V]",
    "A = softmax(QKᵀ/√d_k + M)",
    "Prefill は全位置を並列処理。密な各層は O(BTd² + BT²d) で、素朴なスコア保存は O(BhT²)。出力射影は全位置で O(BTdV)。",
    [3, 4],
  ],
  [
    "M1・M5　学習",
    "logits [B,T,V] と教師 [B,T] → 損失 () → 勾配 [N]",
    "L = −mean log p(正解)",
    "逆伝播用の活性を保持または再計算。AdamW は O(N) で重みと同形の一次・二次モーメントを読み書きする。",
    [1, 5],
  ],
  [
    "M6　推論",
    "最終 logits [B,V] → Sampling [B]",
    "KV 要素数 = 2Bℓh_kv T d_k",
    "Decode の注意は 1 ステップ各層 O(BTd)。ℓ 層の KV Cache と重みの読み出しが小バッチで律速になりやすい。",
    [6],
  ],
  [
    "M7　計算予算",
    "N, D → FLOPs → GPU 時間（各スカラー）",
    "C ≈ 6ND",
    "密な重み N、学習トークン D。実時間（秒）は C を台数、1 台のピーク FLOP/s、MFU の積で割る。長文の注意演算は別途見積もる。",
    [7],
  ],
  [
    "M8　統計評価",
    "同一設問 [n,2] → 対応差 [n] → 区間 [2]",
    "SE = s(差)/√n",
    "独立な設問なら標本標準偏差から標準誤差を推定。対応を保つ R 回の復元抽出と平均は O(Rn)。",
    [8],
  ],
] as const;
const meta = {
  id: "llm-pipeline",
  slug: "overview",
  stage: "overview",
  title: "入力から学習・推論・評価まで",
  mathIds: [],
  notationIds: [],
  source: "concept",
} as const;
function Connector({ fork = false, governance = false }) {
  const style = governance ? "dashed" : "solid";
  return (
    <svg className="wave-edge" viewBox="0 0 300 30" aria-hidden="true">
      <DiagramDefs id={"flow-" + style + String(fork)} />
      {(fork
        ? ["M150 0V10H75V30", "M150 0V10H225V30"]
        : governance
          ? ["M75 0V30", "M225 0V30"]
          : ["M232 0V10H150V30"]
      ).map((d) => (
        <path
          key={d}
          d={d}
          strokeWidth="2"
          {...strokes[style]}
          fill="none"
          markerEnd={`url(#flow-${style}${fork}-${style})`}
        />
      ))}
    </svg>
  );
}
export default function LlmPipelineMap() {
  const [index, select] = useState(2),
    track = useStore($track, { ssr: "initial" });
  const [label, shape, formula, note, links] = nodes[index]!;
  function block(i: number) {
    const [title] = nodes[i]!;
    return (
      <button
        type="button"
        aria-pressed={i === index}
        onClick={() => select(i)}
      >
        {title}
        <small>
          {
            [
              "UTF-8",
              "[T]",
              "[B,T,d]",
              "逆伝播・AdamW",
              "Sampling・KV Cache",
              "6ND",
              "対応差",
            ][i]
          }
        </small>
      </button>
    );
  }
  return (
    <DiagramFrame
      meta={meta}
      legend={[
        { style: "solid", label: "処理の流れ" },
        { style: "dashed", label: "予算と評価の観点" },
      ]}
      caption="工程を選ぶと、形状・計算量・関連する章を確認できます。"
    >
      <div className="wave-flow">
        <div className="wave-pair">
          {block(0)}
          <svg viewBox="0 0 30 20" aria-hidden="true">
            <path
              d="M0 10H28l-7-7m7 7-7 7"
              fill="none"
              {...strokes.solid}
              strokeWidth="2"
            />
          </svg>
          {block(1)}
        </div>
        <Connector />
        {block(2)}
        <Connector fork />
        <div className="wave-pair">
          {block(3)}
          {block(4)}
        </div>
        <Connector governance />
        <div className="wave-pair">
          {block(5)}
          {block(6)}
        </div>
      </div>
      <div className="wave-readout" aria-live="polite">
        <strong>{label}</strong>
        {shape}
        <code>{formula}</code>
        {note}
        <div className="wave-buttons">
          {links.map((n) => {
            const m = course[n - 1]!,
              href = pathFor("learn/" + m.slug);
            return (
              <a
                key={n}
                href={
                  track === "unified"
                    ? href
                    : applyTrackToUrl(new URL(href, location.href).href, track)
                }
              >
                M{n}　{m.title}
              </a>
            );
          })}
        </div>
      </div>
    </DiagramFrame>
  );
}
