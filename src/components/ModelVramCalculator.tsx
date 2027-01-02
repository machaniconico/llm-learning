import { useState } from "react";
import { formatBytesIEC } from "../numerics/cost-models";
import {
  estimateVram,
  type AttentionPreset,
  type VramInput,
} from "../numerics/vram";

export type Settings = Omit<VramInput, "parameterCount">;
const shape = { layers: 32, dModel: 4096, numHeads: 32, headDim: 128 };
const presets = {
  mha: { ...shape, variant: "mha" },
  gqa: { ...shape, variant: "gqa", numKvHeads: 8 },
  mqa: { ...shape, variant: "mqa" },
  mla: { ...shape, variant: "mla", latentDim: 512, ropeDim: 64 },
} satisfies Record<string, AttentionPreset>;
export const initialSettings: Settings = {
  weightPrecision: "q4_0",
  kvPrecision: "fp16",
  contextTokens: 4096,
  batchSize: 1,
  attention: presets.gqa,
};
const tokens = (n: number) => n.toLocaleString("en-US");
export function attentionNote({ variant }: AttentionPreset) {
  return (
    `比較用の仮定（${variant.toUpperCase()}）　32 層、dModel 4096、32 ヘッド、headDim 128` +
    (variant === "gqa"
      ? "、KV 8 ヘッド"
      : variant === "mla"
        ? "、latentDim 512、ropeDim 64"
        : "")
  );
}

export function SizeOptions() {
  return [1, 3, 7, 8, 13, 35, 70, 120].map((n) => (
    <option key={n} value={n * 1e9}>
      {n}B
    </option>
  ));
}

export function ModelVramCalculator({
  settings,
  onChange,
  ready,
}: {
  settings: Settings;
  onChange: (next: Settings) => void;
  ready: boolean;
}) {
  const [parameterCount, setSize] = useState(8e9);
  const { contextTokens, attention, batchSize } = settings;
  const result = estimateVram({ ...settings, parameterCount });
  const parts = [
    ["重み", result.weightBytes, "var(--color-accent)"],
    ["KV キャッシュ", result.kvBytes, "var(--color-value)"],
    ["オーバーヘッド", result.overheadBytes, "var(--color-key)"],
  ] as const;
  const setTokens = (n: number) => onChange({ ...settings, contextTokens: n });
  return (
    <details className="model-vram">
      <summary>VRAM 計算機</summary>
      <p>
        単一 GPU
        での推論を試算します。モデル規模以外の条件は比較表にも反映されます。
      </p>
      <div className="vram-grid">
        <fieldset disabled={!ready}>
          <legend className="sr-only">推論条件</legend>
          <label>
            モデル規模（1B = 10億）
            <select
              value={parameterCount}
              onChange={(e) => setSize(Number(e.target.value))}
            >
              <SizeOptions />
            </select>
          </label>
          <label>
            バッチ（同時系列数）
            <select
              value={batchSize}
              onChange={(e) =>
                onChange({ ...settings, batchSize: Number(e.target.value) })
              }
            >
              {Array.from({ length: 16 }, (_, i) => (
                <option key={i}>{i + 1}</option>
              ))}
            </select>
          </label>
          {(
            [
              ["weightPrecision", "重み精度", ["fp16", "int8", "q8_0", "q4_0"]],
              ["kvPrecision", "KV 精度", ["fp16", "int8"]],
            ] as const
          ).map(([key, label, values]) => (
            <label key={key}>
              {label}
              <select
                value={settings[key]}
                onChange={(e) =>
                  onChange({ ...settings, [key]: e.target.value })
                }
              >
                {values.map((v) => (
                  <option key={v} value={v}>
                    {v.toUpperCase()}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <label className="vram-wide">
            Attention 方式
            <select
              value={attention.variant}
              onChange={(e) =>
                onChange({
                  ...settings,
                  attention: presets[e.target.value as keyof typeof presets],
                })
              }
            >
              {Object.keys(presets).map((v) => (
                <option key={v} value={v}>
                  {v.toUpperCase()}
                </option>
              ))}
            </select>
          </label>
          <p className="vram-wide muted">{attentionNote(attention)}</p>
          <label className="vram-wide">
            コンテキスト（入力＋生成）{" "}
            <strong>{tokens(contextTokens)} tokens</strong>
            <input
              type="range"
              min={1024}
              max={131072}
              step={1024}
              value={contextTokens}
              aria-valuetext={tokens(contextTokens) + " tokens"}
              onChange={(e) => setTokens(e.target.valueAsNumber)}
            />
          </label>
          <div className="model-actions vram-wide">
            {[4096, 8192, 32768, 131072].map((n) => (
              <button
                key={n}
                aria-pressed={contextTokens === n}
                onClick={() => setTokens(n)}
              >
                {tokens(n)}
              </button>
            ))}
          </div>
        </fieldset>
        <div>
          <p role="status" aria-atomic="true">
            推定 VRAM 合計　<strong>{formatBytesIEC(result.totalBytes)}</strong>
          </p>
          <div className="vram-stack" aria-hidden>
            {parts.map(([label, bytes, color]) => (
              <span
                key={label}
                style={{
                  flexGrow: bytes / result.totalBytes,
                  background: color,
                }}
              />
            ))}
          </div>
          <dl>
            {parts.map(([label, bytes, color]) => (
              <div key={label}>
                <dt>
                  <span className="vram-key" style={{ background: color }} />
                  {label}
                </dt>
                <dd>{formatBytesIEC(bytes)}</dd>
              </div>
            ))}
          </dl>
          <h3>GPU 容量別の判定</h3>
          <dl className="vram-gpu-fits">
            {result.gpuFits.map(({ capacityGiB, fits, remainingBytes }) => (
              <div key={capacityGiB}>
                <dt>{capacityGiB} GiB</dt>
                <dd>
                  <span className={fits ? "vram-fit" : "vram-fit vram-over"}>
                    {fits ? "収まる" : "超過"}
                  </span>
                  （{formatBytesIEC(Math.abs(remainingBytes))}{" "}
                  {fits ? "空き" : "不足"}）
                </dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
      <p className="muted">
        オーバーヘッドは 0.5 GiB ＋（重み ＋ KV）の
        10%（バイト単位で切り上げ）。Q8_0 と Q4_0
        はブロック平均での概算です。実際の使用量は混合精度、パディング、ランタイムや入力処理（prefill）時のピークによって変わります。
      </p>
    </details>
  );
}
