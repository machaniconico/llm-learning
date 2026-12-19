import { trainingFlops, gpuHours } from "./cost-models";
export type FermiKind =
  | "train-flops"
  | "gpu-hours"
  | "weight-bytes"
  | "infer-flops-per-token"
  | "kv-bytes"
  | "tokens-per-second-memory-bound"
  | "cost-usd"
  | "wall-clock-hours";
export interface FermiTemplate {
  id: string;
  kind: FermiKind;
  titleJa: string;
  unit: string;
  assumptions: string[];
  params: Record<string, number>;
}

function scenario(
  i: number,
  name: string,
  n: number,
  d: number,
  peak: number,
  util: number,
  gpuCount: number,
  bytesPerParam: number,
  layers: number,
  kvHeads: number,
  seqLen: number,
  batch: number,
  bandwidth: number,
  hours: number,
  pricePerGpuHour: number,
) {
  function task(
    kind: FermiKind,
    title: string,
    unit: string,
    assumption: string,
    params: Record<string, number>,
  ): FermiTemplate {
    return {
      id: kind + "-" + i,
      kind,
      titleJa: name + "で" + title,
      unit,
      assumptions: [assumption],
      params,
    };
  }
  return [
    task(
      "train-flops",
      "全データを学習する演算量",
      "FLOP",
      "各重みの順伝播を2演算、逆伝播を4演算とします。",
      { n, d },
    ),
    task(
      "gpu-hours",
      "必要な延べGPU時間",
      "GPU-hour",
      "ピーク性能に対する実効稼働率は一定とします。",
      { n, d, peak, util },
    ),
    task(
      "weight-bytes",
      "重みを保存する容量",
      "B",
      "重みだけを同じ精度で保存します。",
      { n, bytesPerParam },
    ),
    task(
      "infer-flops-per-token",
      "次の1語片を予測する演算量",
      "FLOP",
      "全重みを1回ずつ使い、積和を2演算とします。",
      { n },
    ),
    task(
      "kv-bytes",
      "鍵と値を保持する容量",
      "B",
      "全層で鍵と値を同じ精度と長さで保持します。",
      { layers, kvHeads, headDim: 128, seqLen, batch, bytesPerElement: 2 },
    ),
    task(
      "tokens-per-second-memory-bound",
      "帯域から決まる生成速度の上限",
      "token/s",
      "1語片ごとに重み全体を読み、ほかの転送は無視します。",
      { weightBytes: n * bytesPerParam, bandwidth },
    ),
    task(
      "cost-usd",
      "GPUの利用料金",
      "USD",
      "延べ時間に対する単価は一定で、保管料は含みません。",
      { gpuHours: hours, pricePerGpuHour },
    ),
    task(
      "wall-clock-hours",
      "並列学習にかかる実時間",
      "hour",
      "通信の負荷は稼働率に含め、全台に均等に割り振ります。",
      { n, d, peak, util, gpuCount },
    ),
  ];
}
export const FERMI_TEMPLATES: readonly FermiTemplate[] = [
  ...scenario(
    1,
    "事前学習",
    7e9,
    140e9,
    312e12,
    0.4,
    1024,
    2,
    32,
    32,
    4096,
    1,
    2e12,
    13000,
    2.5,
  ),
  ...scenario(
    2,
    "小型モデルの試作",
    125e6,
    2e9,
    100e12,
    0.3,
    4,
    4,
    12,
    6,
    1024,
    8,
    5e11,
    2,
    1.2,
  ),
  ...scenario(
    3,
    "長文モデルの追加学習",
    13e9,
    30e9,
    500e12,
    0.5,
    128,
    2,
    40,
    8,
    32768,
    4,
    3e12,
    2500,
    4,
  ),
  ...scenario(
    4,
    "対話モデルの調整",
    3e9,
    5e8,
    200e12,
    0.25,
    8,
    1,
    24,
    4,
    8192,
    2,
    1e12,
    50,
    2,
  ),
];
export function fermiReference(t: FermiTemplate, params = t.params) {
  function read(key: string) {
    const v = params[key]!;
    if (!Number.isFinite(v) || v <= 0)
      throw new RangeError("正の有限値が必要です");
    return v;
  }
  const flops = () => trainingFlops(read("n"), read("d"));
  const hours = () => gpuHours(flops(), read("peak"), read("util"));
  switch (t.kind) {
    case "train-flops":
      return flops();
    case "gpu-hours":
      return hours();
    case "weight-bytes":
      return read("n") * read("bytesPerParam");
    case "infer-flops-per-token":
      return 2 * read("n");
    case "kv-bytes":
      return (
        2 *
        read("layers") *
        read("kvHeads") *
        read("headDim") *
        read("bytesPerElement") *
        read("seqLen") *
        read("batch")
      );
    case "tokens-per-second-memory-bound":
      return read("bandwidth") / read("weightBytes");
    case "cost-usd":
      return read("gpuHours") * read("pricePerGpuHour");
    case "wall-clock-hours":
      return hours() / read("gpuCount");
    default:
      throw new RangeError("未定義の見積りです");
  }
}
