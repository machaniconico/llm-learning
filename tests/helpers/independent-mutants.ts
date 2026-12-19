import { readFileSync } from "node:fs";
import { rootPath } from "./paths";

export interface Replacement {
  id: string;
  description: string;
  from: string;
  to: string;
}

/** Independent bugs applied to tests/numerical/python/reference_impl.py. */
export const INDEPENDENT_MUTANTS: readonly Replacement[] = [
  {
    id: "no-scaling",
    description: "sqrt(d_k) で割らない",
    from: "scores = q @ k.T / np.sqrt(d_k)",
    to: "scores = q @ k.T",
  },
  {
    id: "scale-by-dk",
    description: "sqrt を忘れて d_k で割る",
    from: "scores = q @ k.T / np.sqrt(d_k)",
    to: "scores = q @ k.T / d_k",
  },
  {
    id: "softmax-wrong-axis",
    description: "softmax を行ではなく列方向に取る",
    from: "weights = _softmax(scores)",
    to: "weights = _softmax(scores.T).T",
  },
  {
    id: "no-max-subtraction",
    description: "最大値を引かない不安定な softmax",
    from: "shifted = scores - np.max(scores, axis=-1, keepdims=True)",
    to: "shifted = scores",
  },
  {
    id: "weights-transposed",
    description: "重みを転置して返す",
    from: "return weights @ v, weights",
    to: "return weights @ v, weights.T",
  },
  {
    id: "float32-inputs",
    description: "入力を float32 に落とす",
    from: "q = np.asarray(q, dtype=np.float64)",
    to: "q = np.asarray(q, dtype=np.float32)",
  },
  {
    id: "inverted-mask",
    description: "マスクの真偽が逆",
    from: "scores = np.where(np.asarray(mask, dtype=bool), scores, -np.inf)",
    to: "scores = np.where(np.asarray(mask, dtype=bool), -np.inf, scores)",
  },
  {
    id: "leaky-mask",
    description: "マスク位置を -inf でなく -1 にして情報が漏れる",
    from: "scores = np.where(np.asarray(mask, dtype=bool), scores, -np.inf)",
    to: "scores = np.where(np.asarray(mask, dtype=bool), scores, -1.0)",
  },
  {
    id: "interleaved-heads",
    description: "頭の分割が連続ではなく飛び飛び",
    from: "sl = slice(h * d_head, (h + 1) * d_head)",
    to: "sl = slice(h, d_model, num_heads)",
  },
  {
    id: "no-output-projection",
    description: "出力射影 W_O を掛けない",
    from: "return np.concatenate(heads, axis=-1) @ w_o",
    to: "return np.concatenate(heads, axis=-1)",
  },
  {
    id: "reversed-head-order",
    description: "頭の連結順が逆",
    from: "return np.concatenate(heads, axis=-1) @ w_o",
    to: "return np.concatenate(heads[::-1], axis=-1) @ w_o",
  },
  {
    id: "value-uses-key-weights",
    description: "V の射影に W_K を使う",
    from: "v = x @ w_v",
    to: "v = x @ w_k",
  },
  {
    id: "ignores-causal-flag",
    description: "causal フラグを無視する",
    from: "mask = np.tril(np.ones((n, n), dtype=bool)) if causal else None",
    to: "mask = None",
  },
  {
    id: "upper-triangular-mask",
    description: "因果マスクが上三角になっている",
    from: "np.tril(np.ones((n, n), dtype=bool))",
    to: "np.triu(np.ones((n, n), dtype=bool))",
  },
  {
    id: "causal-off-by-one",
    description: "因果マスクが 1 つ未来まで見える",
    from: "np.tril(np.ones((n, n), dtype=bool))",
    to: "np.tril(np.ones((n, n), dtype=bool), k=1)",
  },
  {
    id: "scale-by-d-model",
    description: "頭ごとの次元でなく d_model で正規化する",
    from: "q = x @ w_q",
    to: "q = (x @ w_q) * np.sqrt(d_head) / np.sqrt(d_model)",
  },
  {
    id: "tiny-query-bias",
    description: "クエリに 1e-6 の定数バイアスが混入する",
    from: "q = x @ w_q",
    to: "q = x @ w_q + 1e-6",
  },
];

export function referenceImplSource(): string {
  return readFileSync(
    rootPath("tests", "numerical", "python", "reference_impl.py"),
    "utf8",
  );
}

export function applyReplacement(source: string, r: Replacement): string {
  const first = source.indexOf(r.from);
  if (first < 0 || source.indexOf(r.from, first + 1) >= 0) {
    throw new Error(`mutant ${r.id}: pattern must occur exactly once`);
  }
  return source.replace(r.from, () => r.to);
}
