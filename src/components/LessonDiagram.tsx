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
  const values = settings.map((n) =>
    lessonValue(kind, { ...inputs, [variable]: n }),
  );
  const [selected, choose] = useState(0);
  const labels: Record<string, [string, string]> = {
    "reuse-value": ["一辺", "面積"],
    "reuse-gradient": ["一辺", "傾き"],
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
  const [input, output] = labels[kind]!;
  const point =
    input +
    " " +
    settings[selected] +
    "　" +
    output +
    " " +
    Number(values[selected]!.toPrecision(5));
  return (
    <div className="read-chart">
      <LiveDiagram
        values={values}
        id={id}
        caption={caption}
        selected={selected}
      />
      <label>
        <span>棒を選ぶ</span>
        <strong>{point}</strong>
        <input
          type="range"
          min="0"
          max={values.length - 1}
          value={selected}
          aria-label={input + "の棒を選ぶ"}
          aria-valuetext={point}
          onChange={(e) => choose(e.currentTarget.valueAsNumber)}
        />
      </label>
    </div>
  );
}
