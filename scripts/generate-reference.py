"""Regenerate the M3 double precision oracle with NumPy 2.5.2."""
import argparse
import json
from pathlib import Path

import numpy as np

SEED = 0
rng = np.random.default_rng(SEED)


def array(n, d):
    return rng.standard_normal((n, d))


def sdpa(q, k, v, causal, mask=None):
    scores = q @ k.T / np.sqrt(q.shape[1])
    if causal:
        scores[np.triu_indices(len(q), 1)] = -np.inf
    if mask is not None:
        scores[~mask] = -np.inf
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return dict(output=weights @ v, weights=weights)


def single(i):
    n, d = 3 + i, 2 + i
    mask = None
    if i >= 4:
        mask = rng.random((n, n)) > .4
        np.fill_diagonal(mask, True)
        if i % 2:
            mask = np.tril(mask)
    args = dict(q=array(n, d), k=array(n, d), v=array(n, 3), causal=i % 2 == 1, mask=mask)
    return dict(id=f"sdpa-{i}", **args, **sdpa(**args))


def multi(h, kv=None):
    g = kv or h
    d = 8
    x = array(5, d)
    q, k, v, o = (array(d, w) for w in (d, d*g//h, d*g//h, d))
    causal = h >= 4
    qs, ks, vs = (np.split(x @ w, count, axis=1) for w, count in ((q,h),(k,g),(v,g)))
    parts = [sdpa(qs[i], ks[i*g//h], vs[i*g//h], causal) for i in range(h)]
    result = dict(id=f"heads-{h}-{kv}", x=x, wQ=q, wK=k, wV=v, wO=o,
                  causal=causal, numHeads=h, weights=[a["weights"] for a in parts],
                  output=np.hstack([a["output"] for a in parts]) @ o)
    if kv:
        result["numKvHeads"] = kv
    return result


def rotate(d):
    positions = np.arange(5)*128
    x = array(len(positions), d)
    theta = 10000. ** (-np.arange(0, d, 2)/d)
    rotated = x.view(np.complex128) * np.exp(1j * np.outer(positions, theta))
    return dict(id=f"rope-{d}", base=10000, positions=positions, x=x,
                output=rotated.view(np.float64))


def helix(m, i):
    a = m * 10000. ** (-2*i/128)
    return dict(m=m, pairIndex=i, headDim=128, base=10000, x=np.cos(a), y=np.sin(a), z=m)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fixtures-dir", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--out-root", type=Path)
    parser.set_defaults(fixtures_dir=None)
    args = parser.parse_args()
    full = args.fixtures_dir is None
    if not full and args.out_root is not None:
        parser.error("--fixtures-dir and --out-root are mutually exclusive")
    root = args.out_root or Path(".")
    if full:
        args.fixtures_dir = root / "tests/fixtures"
    data = dict(schemaVersion=1, generator="scripts/generate-reference.py",
                numpyVersion=np.__version__, seed=SEED,
                sdpa=[single(i) for i in range(6)],
                mha=[multi(h) for h in (1, 2, 4, 8)],
                gqa=[multi(4, g) for g in (1, 2, 4)],
                rope=[rotate(d) for d in (2, 8, 16)],
                ropeHelix=[helix(m, i) for m in range(0, 513, 64) for i in (0, 17)],
                estimate=dict(batch=1, heads=32, seqLen=8192, bytesPerElement=2,
                              bytes=32*8192**2*2))
    payload = (json.dumps(data, default=lambda x: x.tolist(), allow_nan=False)+"\n").encode()
    path = args.fixtures_dir / "m3-attention.json"
    if args.check:
        if not path.is_file() or path.read_bytes() != payload:
            raise SystemExit(f"Reference mismatch: {path}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)

    if full:
        # Isolated mode (-I) removes this script's directory from sys.path.
        import sys
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from reference_data import fixtures
        for slug, data in fixtures():
            payload = (json.dumps(data, default=lambda x: x.tolist(), allow_nan=False)+"\n").encode()
            for directory in ("tests", "public"):
                path = root / directory / "fixtures" / (slug + ".json")
                if args.check:
                    if not path.is_file() or path.read_bytes() != payload:
                        raise SystemExit(f"Reference mismatch: {path}")
                else:
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(payload)


if __name__ == "__main__":
    main()
