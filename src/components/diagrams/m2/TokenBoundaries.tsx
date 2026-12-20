import { diagramMeta } from "../../../content/diagrams/catalog";
import { encode, decode, trainBpe } from "../../../numerics/bpe";
import { DiagramFrame } from "../DiagramFrame";
import { strokes } from "../types";

const text = "猫A1",
  merges = trainBpe("A1", 1);
const bytes = encode(text, []),
  tokens = encode(text, merges);
export default function TokenBoundaries() {
  return (
    <DiagramFrame
      meta={diagramMeta("M2-01")}
      legend={[
        { style: "solid", label: "文字の境界" },
        { style: "dashed", label: "トークンの境界" },
      ]}
      caption={
        <>
          「猫」は3バイトに分かれます。ここでは A と 1 を結合し、番号 256
          を割り当てました。{tokens.length} 個の番号を復号すると「
          {decode(tokens, merges)}」に戻ります。
        </>
      }
    >
      <svg
        viewBox="0 0 326 152"
        role="img"
        aria-label={
          text +
          " のバイト列 " +
          bytes.join("、") +
          " とトークン列 " +
          tokens.join("、")
        }
      >
        {[[...text], bytes, tokens].map((values, row) => {
          let start = 68;
          return (
            <g key={row} transform={"translate(0 " + (row * 54 + 3) + ")"}>
              <text x="4" y="26">
                {["文字", "UTF-8", "ID"][row]}
              </text>
              {values.map((value, i) => {
                const span =
                  row === 0
                    ? encode(String(value), []).length
                    : value === 256
                      ? 2
                      : 1;
                const x = start;
                start += 50 * span;
                return (
                  <g key={i}>
                    <rect
                      x={x + 2}
                      width={50 * span - 4}
                      height="38"
                      rx="4"
                      fill="var(--color-recessed)"
                      strokeWidth="1.6"
                      {...(row === 0
                        ? strokes.solid
                        : row === 2
                          ? strokes.dashed
                          : { stroke: "var(--color-border-strong)" })}
                    />
                    <text x={x + 25 * span} y="25" textAnchor="middle">
                      {value}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
    </DiagramFrame>
  );
}
