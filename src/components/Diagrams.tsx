import {
  attentionShapeTrace,
  scaledDotProductAttention,
} from "../numerics/attention";
import { softmaxRows } from "../numerics/softmax";
import { matrixFromRows, matmul, transpose, zeros } from "../numerics/matrix";
import { attentionScoreMatrixBytes } from "../numerics/cost-models";

const ink = "var(--color-ink)",
  muted = "var(--color-ink-muted)";
export function Mix() {
  // With d_k = 1, the score difference log(3) gives an exact 3:1 ratio.
  const v = matrixFromRows([[8], [4]]);
  const { weights, output } = scaledDotProductAttention(
    matrixFromRows([[1]]),
    matrixFromRows([[Math.log(3)], [0]]),
    v,
  );
  const [a, b] = Array.from(weights.data, (w) => w.toFixed(2));
  return (
    <figure className="diagram">
      <svg
        viewBox="0 0 360 168"
        role="img"
        aria-label="8の4分の3と4の4分の1を足すと7になる"
      >
        {Array.from(v.data, (x, i) => {
          const w = weights.data[i]!,
            y = 15 + i * 66;
          return (
            <g key={i}>
              <text x="10" y={y + 13}>
                V{i + 1} = {x}
              </text>
              <rect
                x="86"
                y={y}
                width="126"
                height="16"
                rx="2"
                fill="var(--color-diagram-track)"
              />
              <rect
                x="86"
                y={y}
                width={126 * w}
                height="16"
                rx="2"
                fill={muted}
              />
              <text x="86" y={y + 36}>
                重み {w.toFixed(2)}
              </text>
              <text x="223" y={y + 14} fill={muted}>
                {(x * w).toFixed(0)}
              </text>
              <path d={`M242 ${y + 8} H257 L278 56`} stroke={ink} fill="none" />
            </g>
          );
        })}
        <circle
          cx="306"
          cy="56"
          r="27"
          fill="none"
          stroke={ink}
          strokeWidth="2"
        />
        <text x="306" y="63" textAnchor="middle" fontSize="22" fill={ink}>
          {output.data[0]!.toFixed(0)}
        </text>
        <text x="180" y="155" textAnchor="middle">
          8 × {a} ＋ 4 × {b} ＝ {output.data[0]!.toFixed(0)}
        </text>
      </svg>
      <figcaption>
        図 3　棒の長さは重みです。重みが大きいほうの値 8
        に近い結果になりました。
      </figcaption>
    </figure>
  );
}
export function Scaling() {
  const q = matrixFromRows([[1, 1, 1, 1]]);
  const k = matrixFromRows([
    [1, 1, 1, 1],
    [0, 0, 0, 0],
  ]);
  const v = matrixFromRows([[1], [0]]);
  const scaled = scaledDotProductAttention(q, k, v);
  const raw = { weights: softmaxRows(matmul(q, transpose(k))) };
  return (
    <figure className="diagram">
      <svg
        viewBox="0 0 360 208"
        role="img"
        aria-label="スコア4と0を2で割る前後で重みの偏りを比較"
      >
        {[raw, scaled].map(({ weights }, i) => {
          const first = weights.data[0]!,
            second = weights.data[1]!;
          return (
            <g key={i} transform={`translate(9 ${i * 104 + 17})`}>
              <text>{i ? "2 で割る　2 と 0" : "割る前　4 と 0"}</text>
              {[first, second].map((weight, index) => (
                <g key={index} transform={`translate(0 ${index * 30 + 24})`}>
                  <text>候補 {index ? "B" : "A"}</text>
                  <rect
                    x="62"
                    y="-12"
                    width="210"
                    height="13"
                    fill="var(--color-diagram-track)"
                  />
                  <rect
                    x="62"
                    y="-12"
                    width={210 * weight}
                    height="13"
                    fill={index ? "none" : ink}
                    stroke={ink}
                    strokeDasharray={index ? "3 2" : undefined}
                  />
                  <text x="342" textAnchor="end">
                    {(100 * weight).toFixed(1)}%
                  </text>
                </g>
              ))}
            </g>
          );
        })}
      </svg>
      <figcaption>
        図 4　d_k が4なら除数は2です。候補 A（塗りつぶし）への集中が弱まり、候補
        B（破線）の重みが増えます。
      </figcaption>
    </figure>
  );
}
export function Heads() {
  const trace = attentionShapeTrace({
    batch: 1,
    seqLen: 3,
    dModel: 8,
    numHeads: 2,
    numKvHeads: 2,
  });
  const [, , n, width] = trace.find((row) => row.name === "q")!.shape;
  return (
    <figure className="diagram">
      <svg
        viewBox="0 0 360 170"
        role="img"
        aria-label="3位置8列の射影を4列ずつ2つのヘッドに分け、結果を同じ順で連結"
      >
        {["射影後", "各ヘッド", "連結後"].map((label, i) => (
          <text key={label} x={56 + i * 124} y="20" textAnchor="middle">
            {label}
          </text>
        ))}
        {[0, 1, 2].map((stage) => (
          <g key={stage}>
            {[0, 1].map((h) => (
              <g
                key={h}
                transform={`translate(${stage === 1 ? 156 : 8 + stage * 124 + h * 48} ${stage === 1 ? 36 + h * 64 : 66})`}
              >
                {Array.from({ length: n! * width! }, (_, i) => (
                  <rect
                    key={i}
                    x={(i % width!) * 12}
                    y={Math.floor(i / width!) * 12}
                    width="10"
                    height="10"
                    rx="1"
                    fill={h ? "none" : ink}
                    stroke={ink}
                    strokeDasharray={h ? "3 2" : undefined}
                  />
                ))}
                <text x="24" y="51" textAnchor="middle">
                  {h ? "B" : "A"}
                </text>
              </g>
            ))}
          </g>
        ))}
        <path
          d="M111 83H125L148 52M125 83L148 117M210 52L233 83H249M210 117L233 83"
          stroke={ink}
          fill="none"
        />
      </svg>
      <figcaption>
        図 5　1行が1語。3行を保ったまま列を A と B
        に分けます。塗りつぶしと破線で区別した各組で注意を計算し、A、B
        の順で横に戻します。
      </figcaption>
    </figure>
  );
}
export function Growth() {
  return (
    <figure className="diagram">
      <svg
        viewBox="0 0 360 164"
        role="img"
        aria-label="系列長が3から6になるとスコアが9個から36個に増える"
      >
        {[3, 6].map((n, i) => {
          const bytes = attentionScoreMatrixBytes({
            batch: 1,
            heads: 1,
            seqLen: n,
            bytesPerElement: 2,
          });
          return (
            <g key={n} transform={`translate(${i ? 270 : 90} 0)`}>
              <text y="17" textAnchor="middle">
                n = {n}
              </text>
              {Array.from({ length: bytes / 2 }, (_, j) => (
                <rect
                  key={j}
                  x={((j % n) - n / 2) * 16}
                  y={80 + (Math.floor(j / n) - n / 2) * 16}
                  width="14"
                  height="14"
                  rx="1"
                  fill={ink}
                />
              ))}
              <text y="153" textAnchor="middle">
                {bytes / 2} 個 · {bytes} B
              </text>
            </g>
          );
        })}
        <path
          d="M145 80H198M190 72L198 80L190 88"
          fill="none"
          stroke={ink}
          strokeWidth="2"
        />
      </svg>
      <figcaption>
        図 7　1マスが1つのスコアです。fp16 では各マスが 2
        B。系列長を2倍にすると、行と列がともに倍になり、容量は4倍になります。
      </figcaption>
    </figure>
  );
}
export function MaskCheck() {
  const n = 4,
    x = zeros(n, 1);
  const { weights } = scaledDotProductAttention(x, x, x, { causal: true });
  return (
    <figure className="diagram">
      <svg
        role="img"
        aria-label="正しい因果マスクでは対角線の右上の重みはすべてゼロ"
        viewBox="0 0 360 172"
      >
        <text x="181" y="17" textAnchor="middle">
          参照先
        </text>
        <text x="51" y="102" textAnchor="middle">
          現在位置
        </text>
        {Array.from(weights.data, (w, index) => {
          const row = Math.floor(index / n),
            col = index % n;
          return (
            <g
              key={index}
              transform={`translate(${109 + col * 36} ${29 + row * 35})`}
            >
              <rect
                width="32"
                height="31"
                rx="2"
                fill={w ? ink : "none"}
                fillOpacity=".15"
                stroke={ink}
                strokeDasharray={w ? undefined : "3 2"}
              />
              <text x="16" y="21" textAnchor="middle">
                {w ? "可" : "0"}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption>
        図
        6　診断の手がかり。上から2行目では、左から2列目までしか読めません。右上に重みがあれば、未来の情報が混じっています。
      </figcaption>
    </figure>
  );
}

export function LookupSentence() {
  return (
    <p className="qkv-sentence">
      <button data-notation-id="Q" className="q">
        Query
      </button>{" "}
      と{" "}
      <button data-notation-id="K" className="k">
        Key
      </button>{" "}
      を照合し、
      <button data-notation-id="V" className="v">
        Value
      </button>{" "}
      を集約します。各記号を押して形状を確認してください。
    </p>
  );
}
export function FormulaMap() {
  return (
    <figure className="diagram">
      <svg
        viewBox="0 0 360 154"
        role="img"
        aria-label="Q と K の照合点を重みに変え、V に掛けて足す"
      >
        <g fontSize="16" textAnchor="middle">
          <text x="44" y="25" fill="var(--color-query)">
            Q　問い
          </text>
          <path
            d="M7 33H81L112 57"
            stroke="var(--color-query)"
            fill="none"
            strokeWidth="2"
          />
          <text x="44" y="99" fill="var(--color-key)">
            K　索引
          </text>
          <path
            d="M7 108H81L112 70"
            stroke="var(--color-key)"
            strokeDasharray="6 3"
            fill="none"
            strokeWidth="2"
          />
          <text x="144" y="68">
            照合点
          </text>
          <path d="M174 63H242M235 56L242 63L235 70" fill="none" stroke={ink} />
          <text x="209" y="48" fontSize="13">
            Softmax
          </text>
          <text x="274" y="68">
            重み
          </text>
          <path
            d="M274 76V111M268 104L274 111L280 104"
            stroke={ink}
            fill="none"
          />
          <text x="144" y="132" fill="var(--color-value)">
            V　値
          </text>
          <path
            d="M110 140H178L215 130"
            stroke="var(--color-value)"
            strokeWidth="3"
            strokeLinecap="round"
            strokeDasharray="1 6"
            fill="none"
          />
          <text x="274" y="136">
            重み付きの和
          </text>
        </g>
      </svg>
      <figcaption>
        実線の Q と破線の K は点数を決めます。点線の V
        は、決まった重みに応じて出力に加わります。
      </figcaption>
    </figure>
  );
}
export function CodeMap() {
  return (
    <div className="code-map">
      <p>
        式の大文字とコードの小文字を対応させましょう。<code>.T</code>{" "}
        は行と列を入れ替える転置です。
      </p>
      <p>
        実線の <code className="q">q</code> と破線の{" "}
        <code className="k">k</code> は最初の行で照合します。点線の{" "}
        <code className="v">v</code> は最後の行で重みに応じて混ぜます。
      </p>
    </div>
  );
}
