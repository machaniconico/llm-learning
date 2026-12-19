import { useState, useRef, useMemo, useEffect } from "react";
import * as Slider from "@radix-ui/react-slider";
import { reuse, surface } from "../numerics/autograd";
import {
  projectPoint,
  clampPitch,
  orbitCameraByKey,
  type Vec3,
  type Camera,
} from "../numerics/projection";
import { createSimulationClient } from "../runtime/simulation-client";
import { LiveDiagram, useFixture, useMission } from "../components/CourseKit";

type Node = { id: string; value: number; grad: number };
const format = (n: number) => Number(n.toPrecision(5));
const operations = [
  "入力 x",
  "入力 y",
  "x × y",
  "tanh(xy)",
  "x × x",
  "定数 1/4",
  "x² ÷ 4",
  "二つの和",
];
const positions = [
  [92, 38],
  [335, 38],
  [318, 140],
  [318, 238],
  [50, 140],
  [157, 140],
  [104, 238],
  [210, 339],
] as const;
const edges = [
  [0, 2],
  [1, 2],
  [2, 3],
  [0, 4],
  [4, 6],
  [5, 6],
  [3, 7],
  [6, 7],
] as const;
function Graph({ nodes, stage }: { nodes: Node[]; stage: number }) {
  return (
    <>
      <figure aria-label="x が積と二乗の両方に使われ、最後に二つの枝が合流する計算グラフ">
        <svg viewBox="0 0 420 390" aria-hidden="true">
          <defs>
            <marker
              id="flow-arrow"
              viewBox="0 0 10 10"
              refX="10"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M0 0L10 5L0 10Z" fill="var(--color-ink-muted)" />
            </marker>
          </defs>
          {edges.map(([from, to]) => {
            const [x, y] = positions[from],
              [u, v] = positions[to];
            return (
              <path
                key={from + "-" + to}
                d={"M" + x + " " + (y + 34) + " L" + u + " " + (v - 34)}
                stroke="var(--color-ink-muted)"
                strokeWidth="1.5"
                markerStart={stage === 2 ? "url(#flow-arrow)" : undefined}
                markerEnd={stage !== 2 ? "url(#flow-arrow)" : undefined}
              />
            );
          })}
          {nodes.map((node, i) => {
            const [x, y] = positions[i]!;
            return (
              <g
                key={node.id}
                transform={"translate(" + x + " " + y + ")"}
                data-testid="graph-node"
                data-graph-id={node.id}
                data-value={stage ? node.value : undefined}
                data-grad={stage === 2 ? node.grad : undefined}
                fontSize="13"
                textAnchor="middle"
              >
                <rect
                  x="-49"
                  y="-34"
                  width="98"
                  height="68"
                  rx="6"
                  stroke={
                    i === 7 ? "var(--color-accent)" : "var(--color-ink-muted)"
                  }
                  fill="var(--color-base)"
                />
                <text y="-12" fill="currentColor" fontWeight="600">
                  {operations[i]}
                </text>
                <text y="6" fill="var(--color-accent)">
                  値 {stage ? format(node.value) : "?"}
                </text>
                <text y="24" fill="var(--color-value)">
                  勾配 {stage === 2 ? format(node.grad) : "?"}
                </text>
              </g>
            );
          })}
        </svg>
        <figcaption>
          入力 x と y の積を tanh に通す枝と、x の二乗を4で割る枝を足します。
          {stage === 2
            ? "逆向きの矢印が伝えるのは、最後の和に対する各点の影響です。"
            : "上から順に計算します。"}
        </figcaption>
      </figure>
      <details>
        <summary>同じ内容を表で確認</summary>
        <table>
          <thead>
            <tr>
              <th>処理</th>
              <th>値</th>
              <th>勾配</th>
            </tr>
          </thead>
          <tbody>
            {nodes.map((n, i) => (
              <tr key={n.id}>
                <th>{operations[i]}</th>
                <td>{stage ? format(n.value) : "?"}</td>
                <td>{stage === 2 ? format(n.grad) : "?"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </>
  );
}

const hooks = () =>
  window as Window & {
    __forceCanvasNull?: boolean;
    __LLM_LEARNING_TEST__?: { simDelayMs: number };
  };
function simulator() {
  return createSimulationClient({
    createWorker: () => {
      const w = new Worker(
        new URL("../runtime/simulation.worker.ts", import.meta.url),
        { type: "module" },
      );
      return {
        postMessage: (message) =>
          w.postMessage({
            ...(message as object),
            delay: hooks().__LLM_LEARNING_TEST__?.simDelayMs ?? 0,
          }),
        terminate: () => w.terminate(),
        addEventListener: (name, fn) => w.addEventListener(name, fn),
      };
    },
  });
}
const rows = Array.from({ length: 17 }, (_, i) =>
  Array.from({ length: 17 }, (_, j) => {
    const x = i / 4 - 2,
      y = j / 4 - 2;
    return { x, y, z: surface(x, y).z };
  }),
);
const grid = [...rows, ...rows.map((_, i) => rows.map((row) => row[i]!))];
type Point = Vec3 & { gradX: number; gradY: number };
function draw(c: CanvasRenderingContext2D, camera: Camera, point: Point) {
  const style = getComputedStyle(c.canvas);
  const color = (name: string) =>
    style.getPropertyValue("--color-" + name).trim();
  const p = (v: Vec3) =>
    projectPoint(v, camera, { cx: 310, cy: 230, scale: 58 });
  c.setTransform(2, 0, 0, 2, 0, 0);
  c.clearRect(0, 0, 620, 460);
  function line(v: Vec3[], ink: string, width: number) {
    c.strokeStyle = color(ink);
    c.lineWidth = width;
    c.beginPath();
    for (const item of v) {
      const { x, y } = p(item);
      c.lineTo(x, y);
    }
    c.stroke();
  }
  c.globalAlpha = 0.55;
  for (const v of grid) line(v, "accent", 1.3);
  c.globalAlpha = 1;
  const origin = { x: 0, y: 0, z: 0 };
  c.font = "bold 18px sans-serif";
  for (const k of ["x", "y", "z"] as const) {
    const end = { ...origin, [k]: k === "z" ? 2.55 : 2.65 };
    const { x, y } = p(end);
    line([origin, end], "ink-muted", 2);
    c.fillStyle = color("ink");
    c.fillText(k, x + 4, y - 4);
  }
  const floor = { ...point, z: 0 };
  c.setLineDash([5, 4]);
  line([origin, { ...origin, x: point.x }, floor, point], "ink", 1.8);
  c.setLineDash([]);
  // The gradient lives in the input plane. Draw a scaled copy at the selected height.
  const tip = {
    x: point.x + 0.45 * point.gradX,
    y: point.y + 0.45 * point.gradY,
    z: point.z,
  };
  const a = p(point),
    b = p(tip),
    angle = Math.atan2(b.y - a.y, b.x - a.x);
  line([point, tip], "warning", 4);
  c.fillStyle = color("warning");
  c.beginPath();
  c.arc(a.x, a.y, 6, 0, Math.PI * 2);
  c.fill();
  if (Math.hypot(b.x - a.x, b.y - a.y) > 5) {
    c.beginPath();
    c.moveTo(b.x, b.y);
    for (const delta of [0.48, -0.48])
      c.lineTo(
        b.x - 11 * Math.cos(angle + delta),
        b.y - 11 * Math.sin(angle + delta),
      );
    c.fill();
  }
}
function Surface() {
  const ref = useRef<HTMLCanvasElement>(null),
    client = useMemo(simulator, []);
  const [camera, rotate] = useState({ yaw: -0.55, pitch: 0.53 }),
    [xy, move] = useState({ x: 1, y: -0.5 }),
    [error, warn] = useState(""),
    [attempt, retry] = useState(0);
  const [sample, render] = useState(() => ({
    ...xy,
    ...surface(xy.x, xy.y),
    requestId: 0,
  }));
  useEffect(() => () => client.dispose(), [client]);
  useEffect(() => {
    let active = true;
    if (error) return;
    void client.request({ type: "surface", ...xy }).then((r) => {
      if (!active || r.status === "stale") return;
      if (r.status === "ok" && r.response.type === "surface-result")
        render(r.response);
      else
        warn(
          r.status === "timeout"
            ? "計算が3秒を超えました。"
            : "計算用 Worker を起動できませんでした。",
        );
    });
    return () => {
      active = false;
    };
  }, [xy, attempt, client, error]);
  const point = error
    ? { ...xy, ...surface(xy.x, xy.y), requestId: 0 }
    : sample;
  useEffect(() => {
    if (error) return;
    const ctx = ref.current?.getContext("2d");
    if (!ctx || hooks().__forceCanvasNull) {
      warn("この環境で Canvas を使用できません。");
      return;
    }
    const paint = () => draw(ctx, camera, sample);
    paint();
    const observer = new MutationObserver(paint);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
    return () => observer.disconnect();
  }, [sample, camera, error]);
  return (
    <div
      data-testid="surface-3d"
      data-state={error ? "fallback" : "ready"}
      data-request-id={point.requestId}
      data-x={point.x}
      data-y={point.y}
      data-z={point.z}
      data-grad-x={point.gradX}
      data-grad-y={point.gradY}
      data-yaw={camera.yaw}
      data-pitch={camera.pitch}
    >
      <h3>二つの入力を地図にする</h3>
      <p>
        床の横と奥に x と y を取ります。そこから上に出力 z
        だけ進んだ点を集めたものが青い曲面です。下の図では tanh(xy) に x
        の二乗の4分の1を足しています。
      </p>
      {(["x", "y"] as const).map((axis) => (
        <div key={axis}>
          <strong>
            {axis} = {xy[axis]}
          </strong>
          <Slider.Root
            value={[xy[axis]]}
            className="slider"
            min={-2}
            max={2}
            step={0.25}
            onValueChange={([v]) => move((old) => ({ ...old, [axis]: v! }))}
          >
            <Slider.Track className="track">
              <Slider.Range />
            </Slider.Track>
            <Slider.Thumb
              aria-label={"入力 " + axis}
              className="thumb"
              data-testid={"surface-" + axis + "-slider"}
            />
          </Slider.Root>
        </div>
      ))}
      {error ? (
        <div data-testid="surface-3d-fallback">
          <p data-testid="surface-3d-fallback-reason">
            {error} 下の数値で確認できます。
          </p>
          <button
            data-testid="surface-3d-retry"
            onClick={() => {
              warn("");
              retry((i) => i + 1);
            }}
          >
            再試行
          </button>
        </div>
      ) : (
        <canvas
          width="1240"
          height="920"
          ref={ref}
          data-testid="surface-3d-canvas"
          style={{ touchAction: "none", width: "100%" }}
          tabIndex={0}
          aria-label="出力の曲面と勾配。ドラッグまたは矢印キーで回転"
          onKeyDown={(e) => {
            if (e.key.startsWith("Arrow")) {
              e.preventDefault();
              rotate((c) => orbitCameraByKey(c, e.key));
            }
          }}
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
          onPointerMove={(e) => {
            if (e.buttons) {
              const { movementX: x, movementY: y } = e;
              rotate((c) => ({
                yaw: c.yaw + x / 80,
                pitch: clampPitch(c.pitch + y / 80),
              }));
            }
          }}
        />
      )}
      <p>
        <strong>高さ z　{format(point.z)}</strong>
        <br />x 方向の傾き　{format(point.gradX)}　y 方向の傾き　
        {format(point.gradY)}
      </p>
      <p>
        矢印キーかドラッグで視点を変えられます。点から伸びる矢印は、高さが最も急に増える床上の方向です。長さは勾配の0.45倍です。傾きが両方0なら矢印は消えます。
      </p>
    </div>
  );
}
export default function AutogradGraphLab({ slug }: { slug: string }) {
  const { mission, complete } = useMission(slug, [
    "順伝播で上から計算する",
    "逆伝播で寄与を追う",
    "同じ入力 a を2以外にする",
  ]);
  const { data, error } = useFixture<{ graph: Node[] }>(slug);
  const [stage, set] = useState(0),
    [input, change] = useState("2");
  const result =
    input.trim() && Number.isFinite(+input) && Math.abs(+input) <= 1000
      ? reuse(+input)
      : null;
  return (
    <div className="lab" data-testid="autograd-lab">
      {mission}
      {error}
      {data && (
        <>
          <div className="row">
            <button
              data-testid="autograd-forward"
              onClick={() => {
                set(1);
                complete(0);
              }}
            >
              順伝播
            </button>
            <button
              data-testid="autograd-backward"
              disabled={!stage}
              onClick={() => {
                set(2);
                complete(1);
              }}
            >
              逆伝播
            </button>
          </div>
          <Graph nodes={data.graph} stage={stage} />
        </>
      )}
      <h3>同じ入力を三度使う</h3>
      <label>
        入力 a（−1000 から1000まで）
        <input
          type="number"
          step="any"
          min="-1000"
          max="1000"
          data-testid="reuse-a"
          value={input}
          onChange={(e) => {
            const v = e.target.value;
            change(v);
            if (v !== "" && Math.abs(+v) <= 1000 && +v !== 2) complete(2);
          }}
        />
      </label>
      {result ? (
        <>
          <p>
            面積 a²＋a　
            <strong data-testid="reuse-value" data-value={result.value}>
              {format(result.value)}
            </strong>
            　勾配　
            <strong data-testid="reuse-grad" data-value={result.grad}>
              {format(result.grad)}
            </strong>
          </p>
          <LiveDiagram
            id="reuse"
            values={[result.value, result.grad]}
            caption="左は式の出力、右は勾配です。負の入力では面積という例えを離れて式として考えます。"
          />
        </>
      ) : (
        <p role="alert">範囲内の数字を入れてください。</p>
      )}
      <Surface />
    </div>
  );
}
