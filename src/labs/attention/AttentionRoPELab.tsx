import { useState, useRef, useEffect, useMemo } from "react";
import * as Slider from "@radix-ui/react-slider";
import { line } from "d3-shape";
import { scaleLinear } from "d3-scale";
import { z } from "zod";
import { attentionShapeTrace } from "../../numerics/attention";
import {
  kvCacheBytes,
  attentionWeightParams,
  formatBytesIEC,
} from "../../numerics/cost-models";
import { ropeHelixPoint, ropeDecayCurve } from "../../numerics/rope";
import {
  projectPoint,
  clampPitch,
  orbitCameraByKey,
} from "../../numerics/projection";
import { createSimulationClient } from "../../runtime/simulation-client";
import {
  compareRotations,
  withRotation,
  withoutRotation,
} from "../../numerics/rope-comparison";
import {
  createPredictionGate,
  type PredictionLogEntry,
} from "../../domain/assessment/prediction-gate";
import { db, labId } from "../../stores/session";
const variants = ["mha", "mqa", "gqa", "mla"] as const;
const settings = z.object({
  variant: z.enum(variants),
  m: z.number().int().min(0).max(512),
  i: z.number().int().min(0).max(63),
});
type Settings = z.infer<typeof settings>;
const defaults: Settings = { variant: "mha", m: 0, i: 0 };
const decay = line<number>()
  .x((_, i) => i)
  .y((y) => 91 - 82 * y)(Array.from(ropeDecayCurve(128, 512)));
const hints = [
  "方式を切り替える",
  "位置 m を256以上にする",
  "ペア i を1以上にする",
  "完了。回転の速さの違いを比べてください。",
];
const hooks = () =>
  window as Window & {
    __LLM_LEARNING_TEST__?: { simDelayMs: number };
    __forceCanvasNull?: boolean;
  };
function simulation() {
  return createSimulationClient({
    createWorker: () => {
      const worker = new Worker(
        new URL("../../runtime/simulation.worker.ts", import.meta.url),
        { type: "module" },
      );
      return {
        postMessage: (message) =>
          worker.postMessage({
            ...(message as object),
            delay: hooks().__LLM_LEARNING_TEST__?.simDelayMs ?? 0,
          }),
        terminate: () => worker.terminate(),
        addEventListener: (type, listener) =>
          worker.addEventListener(type, listener),
      };
    },
  });
}
function Orbit({ m, i }: Settings) {
  const [camera, rotate] = useState({ yaw: 0.4, pitch: 0.34 }),
    [error, setError] = useState(""),
    [attempt, retry] = useState(0);
  const canvas = useRef<HTMLCanvasElement>(null),
    client = useMemo(simulation, []);
  const [result, show] = useState({
    id: 0,
    m: 0,
    i: 0,
    point: ropeHelixPoint(0, 0, 128),
  });
  useEffect(() => () => client.dispose(), [client]);
  useEffect(() => {
    let live = true;
    client
      .request({ type: "rope", m, pairIndex: i, headDim: 128, base: 10000 })
      .then((r) => {
        if (!live || r.status === "stale") return;
        if (r.status === "ok" && r.response.type === "rope-result")
          show({ id: r.response.requestId, m, i, point: r.response.helix });
        else
          setError(
            r.status === "timeout"
              ? "計算が3秒を超えました。"
              : "計算用 Worker を開始できません。",
          );
      });
    return () => {
      live = false;
    };
  }, [m, i, attempt, client]);
  const current = result.m === m && result.i === i;
  const point = current ? result.point : ropeHelixPoint(m, i, 128);
  useEffect(() => {
    if (error) return;
    const c = canvas.current?.getContext("2d");
    if (!c || hooks().__forceCanvasNull) {
      setError("Canvas を利用できません。");
      return;
    }
    const color = getComputedStyle(canvas.current!).getPropertyValue(
      "--color-ink-muted",
    );
    const start = Math.min(488, Math.max(0, m - 12));
    const project = (p: typeof point) =>
      projectPoint({ ...p, z: (p.z - start - 12) / 7 }, camera, {
        cx: 200,
        cy: 175,
        scale: 80,
      });
    c.clearRect(0, 0, 400, 350);
    c.strokeStyle = color;
    c.lineWidth = 3;
    c.beginPath();
    for (let j = 0; j <= 240; j++) {
      const p = project(ropeHelixPoint(start + j / 10, i, 128));
      c.lineTo(p.x, p.y);
    }
    c.stroke();
    const p = project(point);
    c.beginPath();
    c.arc(p.x, p.y, 10, 0, 2 * Math.PI);
    c.fillStyle = color;
    c.fill();
  }, [point, i, m, error, camera]);
  return (
    <>
      <div className="pair">
        <div
          data-testid="rope-2d"
          data-request-id={current ? result.id : undefined}
          data-m={m}
          data-pair-index={i}
          data-x={point.x}
          data-y={point.y}
        >
          <strong>2D · 単位円</strong>
          <svg
            viewBox="-120 -105 240 210"
            role="img"
            aria-label="位置に応じて回転する単位ベクトル"
          >
            <circle r="85" fill="none" stroke="currentColor" />
            <path
              d="M-105 0H105 M0 -100V100"
              stroke="currentColor"
              strokeDasharray="3 4"
            />
            <line
              x2={85 * point.x}
              y2={-85 * point.y}
              stroke="var(--color-ink-muted)"
              strokeWidth="3"
            />
            <circle
              cx={85 * point.x}
              cy={-85 * point.y}
              r="6"
              fill="var(--color-ink-muted)"
            />
          </svg>
          <code>
            ({point.x.toFixed(4)}, {point.y.toFixed(4)})
          </code>
        </div>
        <div
          data-testid="rope-3d"
          data-state={
            error ? "fallback" : current && result.id ? "ready" : "loading"
          }
          data-request-id={result.id}
          data-m={result.m}
          data-x={result.point.x}
          data-y={result.point.y}
          data-z={result.m}
          data-yaw={camera.yaw}
          data-pitch={camera.pitch}
        >
          <strong>3D · 位置軸を加える</strong>
          {error ? (
            <div data-testid="rope-3d-fallback">
              <p data-testid="rope-3d-fallback-reason">
                {error} 2D で続けられます。
              </p>
              <button
                data-testid="rope-3d-retry"
                onClick={() => {
                  setError("");
                  retry((n) => n + 1);
                }}
              >
                再試行
              </button>
            </div>
          ) : (
            <>
              <canvas
                ref={canvas}
                width="400"
                height="350"
                aria-label="回転螺旋。矢印キーまたはドラッグで視点を移動"
                tabIndex={0}
                data-testid="rope-3d-canvas"
                onKeyDown={(e) => {
                  if (e.key.startsWith("Arrow")) {
                    e.preventDefault();
                    rotate((c) => orbitCameraByKey(c, e.key));
                  }
                }}
                onPointerDown={(e) =>
                  e.currentTarget.setPointerCapture(e.pointerId)
                }
                onPointerMove={(e) => {
                  if (e.buttons) {
                    const { movementX: x, movementY: y } = e;
                    rotate((c) => ({
                      yaw: c.yaw + x / 70,
                      pitch: clampPitch(c.pitch + y / 70),
                    }));
                  }
                }}
              />
              <small>ドラッグまたは矢印キーで回転</small>
            </>
          )}
        </div>
      </div>
      <h4>距離による減衰 · 全ペアの平均余弦</h4>
      <svg
        data-testid="rope-decay-curve"
        viewBox="-8 0 534 140"
        aria-label="位置差0から512までの平均余弦"
        role="img"
      >
        <path
          d="M0 0V109M0 91H512"
          stroke="currentColor"
          strokeDasharray="2 3"
        />
        <path
          d={decay ?? ""}
          fill="none"
          stroke="var(--color-ink-muted)"
          strokeWidth="1.6"
        />
        <g fill="currentColor">
          <text y="130">0</text>
          <text x="480" y="130">
            512
          </text>
        </g>
      </svg>
      <p>
        同じペアでは位置差が同じなら内積も同じです。全ペアを平均しても単調には減りません。
      </p>
    </>
  );
}
const segmenter = new Intl.Segmenter("ja", { granularity: "grapheme" });
function tokenLabel(text: string) {
  const parts = [];
  for (const { segment } of segmenter.segment(text)) {
    parts.push(segment);
    if (parts.length === 3) break;
  }
  return parts.join("");
}
function Heatmap() {
  const [text, edit] = useState("猫 が 箱 に 入った"),
    [causal, toggle] = useState(false);
  const tokens = text.trim().split(/\s+/).filter(Boolean);
  const [map, set] = useState<{ weights: number[][]; causal: boolean }>({
    weights: [],
    causal: false,
  });
  const { weights } = map;
  const client = useMemo(simulation, []);
  useEffect(() => () => client.dispose(), [client]);
  const seed = Array.from(text).reduce(
    (s, c) => (Math.imul(s, 31) + c.codePointAt(0)!) | 0,
    1,
  );
  useEffect(() => {
    if (tokens.length < 1 || tokens.length > 64) {
      set({ weights: [], causal });
      return;
    }
    client
      .request({
        type: "attention-map",
        numHeads: 1,
        dK: 32,
        seqLen: tokens.length,
        causal,
        seed,
      })
      .then((r) => {
        if (r.status === "ok" && r.response.type === "attention-map-result")
          set({ weights: r.response.weights[0]!, causal });
        else if (r.status !== "stale") set({ weights: [], causal });
      });
  }, [causal, tokens.length, seed, client]);
  const opacity = scaleLinear([0, 1], [0, 1]);
  return (
    <>
      <h3>参照の強さを読む</h3>
      <label>
        空白区切りのトークン（1〜64 個）
        <input
          value={text}
          data-testid="heatmap-tokens"
          onChange={(e) => edit(e.target.value)}
        />
      </label>
      <p>
        入力を乱数の種にした Q・K
        の計算例です。行が問い合わせ、列が参照先。濃いほど重みが大きくなります。
      </p>
      <button
        role="switch"
        data-testid="mask-causal-toggle"
        aria-checked={map.causal}
        onClick={() => toggle(!causal)}
      >
        因果マスク · {map.causal ? "有効" : "無効"}
      </button>
      <div
        data-testid="attention-heatmap"
        data-input-keys="tokens,causal"
        className="heat"
      >
        {weights.length ? (
          <svg
            role="img"
            aria-label="トークン間の注意重み"
            viewBox={[-1, -1, weights.length + 1, weights.length + 1].join(" ")}
          >
            {weights.map((row, i) => (
              <g key={i}>
                <text x="-.96" y={i + 0.6} fontSize=".25" fill="currentColor">
                  {tokenLabel(tokens[i] ?? "")}
                </text>
                <text x={i + 0.06} y="-.25" fontSize=".25" fill="currentColor">
                  {tokenLabel(tokens[i] ?? "")}
                </text>
                {row.map((w, j) => (
                  <rect
                    data-testid="heatmap-cell"
                    key={j}
                    data-row={i}
                    data-col={j}
                    data-weight={w}
                    x={j}
                    y={i}
                    width=".96"
                    height=".96"
                    fill="var(--color-ink-muted)"
                    fillOpacity={opacity(w)}
                    stroke="var(--color-border)"
                    strokeWidth=".01"
                  >
                    <title>
                      {tokens[i]} → {tokens[j]} · {w.toFixed(4)}
                    </title>
                  </rect>
                ))}
              </g>
            ))}
          </svg>
        ) : (
          <p>入力数または計算環境を確認してください。</p>
        )}
      </div>
    </>
  );
}
const choices = {
  "a-greater": "A のほうが大きい",
  "b-greater": "B のほうが大きい",
  equal: "同じ",
};
const pair = (values: number[]) => "(" + values.join(", ") + ")";
const percentages = (weights: number[]) =>
  weights.map((w) => (100 * w).toFixed(2) + "%").join("、");
const experimentId = "ablate-rope-middle";
const predictions = db.table<PredictionLogEntry>("predictionLogs");
function previousPrediction() {
  return predictions
    .filter(
      (row) =>
        row.experimentId === experimentId &&
        row.predictionText.trim().length > 0 &&
        Object.hasOwn(choices, row.choice) &&
        row.predictedAt >= 0 &&
        row.revealedAt !== null &&
        row.revealedAt >= row.predictedAt,
    )
    .first();
}
function Prediction() {
  const [saved, remember] = useState<PredictionLogEntry>();
  const [error, warn] = useState("");
  const [pending, setPending] = useState(true);
  useEffect(() => {
    let live = true;
    previousPrediction()
      .then(
        (row) => {
          if (live) remember(row);
        },
        () => {
          if (live) warn("前回の予測を読み込めませんでした。");
        },
      )
      .finally(() => {
        if (live) setPending(false);
      });
    return () => {
      live = false;
    };
  }, []);
  const log = useMemo(
    () => saved && { ...saved, result: compareRotations() },
    [saved],
  );
  return (
    <form
      data-testid="prediction-gate"
      onSubmit={async (e) => {
        e.preventDefault();
        const data = new FormData(e.currentTarget);
        const gate = createPredictionGate({
          nowMs: Date.now,
          resolveResult: compareRotations,
        });
        const entry = gate.submitPrediction(
          experimentId,
          String(data.get("reason")),
          String(data.get("choice")),
          Date.now(),
        );
        if (!entry.ok) return warn("予測の根拠を一言書いてください。");
        const result = gate.getExperimentResult(experimentId);
        if (!result) return;
        setPending(true);
        warn("");
        try {
          // Serialize competing tabs so only the first prediction is recorded.
          const first = await db.transaction("rw", predictions, async () => {
            const previous = await previousPrediction();
            if (previous) return previous;
            const row = gate.getLog()[0]!;
            await predictions.add(row);
            return row;
          });
          remember(first);
        } catch {
          warn("予測を保存できませんでした。再度お試しください。");
        } finally {
          setPending(false);
        }
      }}
    >
      <h3>予測 · 回転を外して比べる</h3>
      <p>
        位置 0、1、2 に索引が一つずつあります。最後の位置から見て、
        真ん中の索引に付く重みはどちらの設定で大きいでしょうか。
      </p>
      <p>
        この実験だけで使う幅 2 の入力です。問いは {pair(withRotation.q)}、
        索引は順に {withRotation.keys.map(pair).join("、")} です。
      </p>
      <p
        data-testid="prediction-setting-a"
        data-setting={JSON.stringify(withRotation)}
      >
        <strong>A　回転あり</strong>
        　問いと各索引をそれぞれの位置の数だけラジアン単位で回します。
      </p>
      <p
        data-testid="prediction-setting-b"
        data-setting={JSON.stringify(withoutRotation)}
      >
        <strong>B　回転なし</strong>　同じ問いと索引を元の向きで使います。
      </p>
      <fieldset key={saved?.predictedAt ?? "new"} disabled={pending || !!log}>
        <legend>真ん中の重みの予測</legend>
        {Object.entries(choices).map(([id, label]) => (
          <label key={id}>
            <input
              required
              defaultChecked={saved?.choice === id}
              data-testid={"prediction-choice-" + id}
              type="radio"
              name="choice"
              value={id}
            />
            {label}
          </label>
        ))}
        <label>
          根拠
          <textarea
            defaultValue={saved?.predictionText}
            data-testid="prediction-text"
            required
            name="reason"
          />
        </label>
        <button data-testid="prediction-submit">予測を確定して実験</button>
      </fieldset>
      {error && <p role="alert">{error}</p>}
      {log && (
        <div
          role="status"
          data-testid="experiment-result"
          data-predicted-at={log.predictedAt}
          data-revealed-at={log.revealedAt}
          data-setting-a-value={log.result.a.middle}
          data-setting-b-value={log.result.b.middle}
          data-direction={log.result.direction}
        >
          <p>
            <strong>結果　{choices[log.result.direction]}</strong>
            。真ん中の重みは A で {log.result.a.middle.toFixed(6)}、B で{" "}
            {log.result.b.middle.toFixed(6)} です。
          </p>
          <p>
            位置 0、1、2 の順に重みを並べてみましょう。
            <br />
            A　{percentages(log.result.a.weights)}
            <br />
            B　{percentages(log.result.b.weights)}
          </p>
          <p>
            回転で先頭の索引と問いの向きが近づき、先頭の取り分が増えました。合計は
            1 なので、真ん中の重みは他の索引との相性にも左右されます。
          </p>
        </div>
      )}
    </form>
  );
}
export default function Lab() {
  const [state, set] = useState(defaults),
    [step, mark] = useState(0),
    touched = useRef(false);
  const { variant } = state;
  useEffect(() => {
    void db
      .table("labProgress")
      .get(labId)
      .then((row) => {
        const stored = settings.safeParse(row?.state);
        if (!touched.current && stored.success) {
          set(stored.data);
          mark(row.missionStep);
        }
      });
  }, []);
  function change(patch: Partial<Settings>) {
    touched.current = true;
    const next = { ...state, ...patch };
    const missionStep =
      step +
      Number(
        [next.variant !== variant, next.m >= 256, next.i !== 0][step] ?? false,
      );
    mark(missionStep);
    set(next);
    void db.transaction("rw", "labProgress", async () => {
      const rows = db.table("labProgress");
      const previous = await rows.get(labId);
      const progress = Math.max(missionStep, previous?.missionStep ?? 0);
      await rows.put({
        labId,
        missionStep: progress,
        completed: progress === 3,
        state: { ...previous?.state, ...next },
        updatedAtMs: Date.now(),
      });
    });
  }
  const config = {
    variant,
    batch: 1,
    seqLen: 8192,
    dModel: 4096,
    numHeads: 32,
    headDim: 128,
    layers: 32,
    numKvHeads: variant === "mqa" ? 1 : variant === "gqa" ? 8 : 32,
    latentDim: 512,
    ropeDim: 64,
    bytesPerElement: 2,
  };
  const kv = kvCacheBytes(config, config),
    params = attentionWeightParams(config) * 2;
  return (
    <div
      data-radius="panel"
      className="panel lab"
      data-testid="attention-rope-lab"
    >
      <div
        className="mission"
        data-testid="micro-mission"
        data-total-steps="3"
        data-completed-steps={step}
        data-complete={step === 3}
      >
        実験課題　{step} / 3　{hints[step]}
      </div>
      <div role="radiogroup" aria-label="注意方式" className="row">
        {variants.map((v) => (
          <button
            role="radio"
            key={v}
            aria-checked={variant === v}
            data-testid={"variant-" + v}
            onClick={() => change({ variant: v })}
          >
            {v.toUpperCase()}
          </button>
        ))}
      </div>
      <p>
        {
          {
            mha: "Multi-Head Attention は各ヘッドに専用の K と V を持ちます。",
            mqa: "Multi-Query Attention は全ヘッドで1組の K と V を共有します。",
            gqa: "Grouped-Query Attention は4頭ずつを束ね、各組で K と V を共有します。",
            mla: "Multi-Head Latent Attention は圧縮した表現から K と V を復元します。",
          }[variant]
        }
        32層、32頭、系列長8192、fp16。
        {variant === "mla"
          ? "潜在幅512と位置成分64を保存。表の K・V は復元後の形状です。"
          : "KV ヘッドは " + config.numKvHeads + " 個です。"}
      </p>
      {(
        [
          ["kv", kv],
          ["weights", params],
        ] as const
      ).map(([id, bytes]) => (
        <div
          key={id}
          data-testid={id + "-bar"}
          data-bytes={bytes}
          data-metric=""
        >
          {id === "kv" ? "KV キャッシュ" : "注意層の重み"} ·{" "}
          {formatBytesIEC(bytes)}
          <div className="meter">
            <div
              style={{ width: (100 * bytes) / Math.max(kv, params) + "%" }}
            />
          </div>
        </div>
      ))}
      <table>
        <caption>テンソルの流れ · 1層</caption>
        <tbody>
          {attentionShapeTrace(config).map(({ name, shape }) => (
            <tr
              key={name}
              data-testid="shape-row"
              data-name={name}
              data-shape={shape.join(",")}
            >
              <th>
                <span className={name}>{name}</span>
              </th>
              <td data-metric="">{shape.join(" × ")}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h3>RoPE · 位置を角度に置き換える</h3>
      <p>
        隣り合う2成分を1組にして、位置 m に比例する角度だけ回転します。ペア番号
        i が大きいほどゆっくり回ります。ここではヘッド幅128、基数10000です。
      </p>
      <p>
        <code>θᵢ = 10000^(-2i / 128)</code>
        <br />
        <code>(cos(mθᵢ), sin(mθᵢ), m)</code>
        <br />
        螺旋は位置軸を縮めて24区間を表示します。真上から見ると2D
        の単位円に重なります。
      </p>
      {(["m", "i"] as const).map((k) => (
        <div key={k}>
          <strong>
            {k === "m" ? "位置 m" : "周波数ペア i"} = {state[k]}
          </strong>
          <Slider.Root
            className="slider"
            value={[state[k]]}
            max={k === "m" ? 512 : 63}
            onValueChange={([v]) => change({ [k]: v })}
          >
            <Slider.Track className="track">
              <Slider.Range />
            </Slider.Track>
            <Slider.Thumb
              className="thumb"
              aria-label={k === "m" ? "位置 m" : "周波数ペア i"}
              data-testid={"rope-" + k + "-slider"}
            />
          </Slider.Root>
        </div>
      ))}
      <Orbit {...state} />
      <Prediction />
      <Heatmap />
    </div>
  );
}
