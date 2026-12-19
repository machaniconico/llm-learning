import numpy as np


def _softmax(scores):
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def scaled_dot_product_attention(q, k, v, mask=None):
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    d_k = q.shape[-1]
    scores = q @ k.T / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(np.asarray(mask, dtype=bool), scores, -np.inf)
    weights = _softmax(scores)
    return weights @ v, weights


def multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads, causal=False):
    x = np.asarray(x, dtype=np.float64)
    n, d_model = x.shape
    d_head = d_model // num_heads
    q = x @ w_q
    k = x @ w_k
    v = x @ w_v
    mask = np.tril(np.ones((n, n), dtype=bool)) if causal else None
    heads = []
    for h in range(num_heads):
        sl = slice(h * d_head, (h + 1) * d_head)
        out, _ = scaled_dot_product_attention(q[:, sl], k[:, sl], v[:, sl], mask)
        heads.append(out)
    return np.concatenate(heads, axis=-1) @ w_o
