import type { course } from "../../domain/curriculum/course";
import { diagramCatalog } from "./catalog";

type Summary = {
  formula: string;
  meaning: string;
  cost: string;
  bug: string;
  tradeoff: string;
};

export const summaries: Record<(typeof course)[number]["slug"], Summary> = {
  "m1-autograd": {
    formula: "f(a) = a² + a    df/da = a + a + 1",
    meaning:
      "同じ変数を使うたびに逆伝播の経路が増える。各辺の寄与を合流点で足す。",
    cost: "定数時間のスカラー演算で、節点 V・辺 E の逆伝播は O(V + E) 時間。グラフ込みの保存量も O(V + E)。",
    bug: "共有変数の勾配を代入で更新すると、最後に通った辺の寄与だけが残る。",
    tradeoff: "中間値の保存を減らすと、逆伝播で順伝播の一部を再計算する。",
  },
  "m2-bpe": {
    formula: "V = 256 + m    P = V × d",
    meaning:
      "特殊トークンを除き、256 バイト種に m 個の新規結合を加える。幅 d の埋め込み表は P 要素。",
    cost: "長さ T の列から埋め込みを取り出す時間は O(Td)。表は O(Vd)、出力は O(Td)。",
    bug: "ID ごとに UTF-8 復号すると、複数バイトにまたがる文字が欠ける。",
    tradeoff:
      "語彙を増やすと系列を短くできる一方、埋め込み表と全語彙への出力計算が大きくなる。",
  },
  "m3-attention": {
    formula: "Y = softmax_rows(QKᵀ / √d_k + M) V",
    meaning:
      "因果マスク M は未来だけ −∞、他は 0。各行の重みで値ベクトルを混ぜる。",
    cost: "長さ T、キーと値の幅 d (= d_k) の単一ヘッドで O(T² d) 時間。スコア行列を展開すると O(T²) メモリ。",
    bug: "未来の点数を 0 に置くと exp(0) = 1 が残り、未来の値が混ざる。",
    tradeoff:
      "ブロックごとに正規化統計を更新すれば全スコアの保存を省けるが、逆伝播で重みの再計算が必要になる。",
  },
  "m4-transformer-gpt": {
    formula: "y = x + F(LN(x))",
    meaning:
      "Pre-LN の各サブ層は正規化した入力から差分を作り、元の入力に足す。",
    cost: "長さ T、幅 d、FFN 幅が d に比例する密な 1 ブロックは O(Td² + T²d) 時間、重みは O(d²)。",
    bug: "残差を切ると入力勾配の恒等経路が消え、深い層から信号を戻しにくくなる。",
    tradeoff:
      "入力と出力の重み共有で語彙数 × d 個を節約できるが、二つの表を独立に最適化できない。",
  },
  "m5-training-bugzoo": {
    formula: "g′ = g × min(1, c / ‖g‖₂)",
    meaning:
      "正の上限 c を超えた勾配だけ、向きを保って縮める。ゼロ勾配はそのまま返す。",
    cost: "N 個の勾配のノルム計算と縮小は O(N) 時間。AdamW の一次・二次モーメントは合計 2N 要素。",
    bug: "混合精度で損失スケールを戻す前にクリップすると、実効上限が c をスケールで割った値になる。",
    tradeoff:
      "上限を下げると突発的な勾配を抑えられるが、有用な大きな勾配も縮める。",
  },
  "m6-sampling-kvcache": {
    formula: "p = softmax(s / τ)\nKV bytes = 2LT h_kv d_h b",
    meaning:
      "温度 τ > 0 でロジット s を調整する。1 系列・L 層で、各位置に h_kv ヘッド × 幅 d_h の K と V を各要素 b バイトで保存。",
    cost: "モデル固定で長さ T の全履歴を参照する Decode は 1 トークンあたり O(T) の計算と KV 読み込み。容量も O(T) で、長文では帯域が律速になりやすい。",
    bug: "キャッシュに追記する位置を 0 に戻すと、RoPE の相対位相がずれる。",
    tradeoff:
      "KV ヘッドを共有すると容量と読み出し量を削減できるが、独立に持てるキーと値が減る。",
  },
  "m7-scaling-estimation": {
    formula: "C ≈ 6ND    H = C / (3600 P u)",
    meaning:
      "密なモデルの N パラメータと D 学習トークンから FLOP を概算し、1 台のピーク性能 P（FLOP/s）と利用率 u で延べ GPU 時間 H に換算。",
    cost: "重みの積和が支配的なら O(ND) 演算、重みは O(N)。長文では注意の二次項を別途見積もる。",
    bug: "実測の実効性能にもう一度 MFU を掛けると、必要時間を過大評価する。",
    tradeoff:
      "並列台数を増やすと所要時間を短縮できるが、通信で利用率が下がれば延べ GPU 時間は増える。",
  },
  "m8-eval-statistics": {
    formula: "p̂ = k / n    SE ≈ √(p̂(1 − p̂) / n)",
    meaning:
      "独立で同じ成功確率の n 問中 k 問正解したときの標準誤差の推定値。端点では正規近似に頼れない。",
    cost: "正解率は O(n) 時間、逐次集計で O(1) 追加メモリ。B 回の通常のブートストラップは O(Bn) 時間。",
    bug: "同じ設問で比較した二つのモデルを別々に再標本化すると、差の分散から共分散項が抜ける。",
    tradeoff:
      "同じ正解率で標準誤差を半分にするには、独立な設問が 4 倍必要になる。",
  },
};

export function chapterDiagrams(slug: string) {
  return diagramCatalog.filter((entry) => entry.slug === slug);
}
