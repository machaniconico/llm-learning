import { DiagramError } from "./diagrams/DiagramError";
import { useState } from "react";
import { LiveDiagram } from "./CourseKit";
import { lessonValue } from "../numerics/lesson-math";
export default function LessonDiagram({
  kind,
  variable,
  settings,
  inputs,
  caption,
  id,
}: {
  kind: string;
  variable: string;
  settings: number[];
  inputs: Record<string, unknown>;
  caption: string;
  id: string;
}) {
  const [selected, choose] = useState(0);
  const labels: Record<string, [string, string]> = {
    "reuse-value": ["一辺", "面積"],
    "reuse-gradient": ["一辺", "傾き"],
    central: [variable === "h" ? "刻み幅" : "一辺", "中心差分"],
    embedding: [variable === "v" ? "語彙数" : "次元数", "重みの数"],
    residual: [variable === "x" ? "入力" : "変換値", "残差加算後"],
    norm: ["長さの上限", "元の勾配ノルム"],
    cached: ["生成回数", "キャッシュ利用時の累計位置数"],
    parallel: [variable === "gpus" ? "GPU 台数" : "延べ時間", "所要時間"],
    rate: [variable === "k" ? "正答数" : "問題数", "正答率"],
    margin: [variable === "n" ? "問題数" : "正答率", "誤差幅"],
    factor: [variable === "e" ? "見積もり" : "実測", "倍率"],
    vocabulary: ["結合回数", "語彙数"],
    compression: ["結合回数", "平均バイト数"],
    split: ["組の数", "各組の幅"],
    surprise: ["正解の確率", "損失"],
    warmup: ["更新回数", "学習率"],
    clip: ["長さの上限", "第1成分"],
    temperature: ["温度", "先頭の確率"],
    positions: ["生成回数", "累計位置数"],
    flops: ["重みの数", "演算数"],
    "gpu-time": ["稼働率", "延べ時間"],
    se: [variable === "n" ? "問題数" : "正答率", "標準誤差"],
  };
  if (!Object.hasOwn(labels, kind) || !settings.length)
    return <DiagramError message={caption + "（この図は表示できません）"} />;
  const values = settings.map((n) =>
    lessonValue(kind, { ...inputs, [variable]: n }),
  );
  const [input, output] = labels[kind]!;
  const index = Math.min(selected, settings.length - 1);
  const point =
    input +
    " " +
    settings[index] +
    "　" +
    output +
    " " +
    Number(values[index]!.toPrecision(5));
  return (
    <div className="read-chart">
      <LiveDiagram values={values} id={id} caption={caption} selected={index} />
      <label>
        <span>棒を選ぶ</span>
        <strong>{point}</strong>
        <input
          type="range"
          min="0"
          max={values.length - 1}
          value={index}
          aria-label={input + "の棒を選ぶ"}
          aria-valuetext={point}
          onChange={(e) => choose(e.currentTarget.valueAsNumber)}
        />
      </label>
    </div>
  );
}
