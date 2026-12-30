import hashlib
import json
import shlex
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from small_llm import benchmark
from small_llm.config import (
    ExportBenchmarkConfig,
    ExportConfig,
    LoRAConfig,
    ModelConfig,
    SFTConfig,
    TrainConfig,
)
from small_llm.export import (
    build_ollama_guide,
    export_model,
    list_exports,
    load_int8_checkpoint,
    read_export,
)
from small_llm.lora import merge_adapter_run
from small_llm.model import Transformer
from small_llm.tokenizer import SPECIAL, TOKENIZER, fingerprint, train_tokenizer
from small_llm.train_pretrain import checkpoint, pretrain
from small_llm.train_sft import sft


def source(tied=True, width=32):
    tok = train_tokenizer(["Hello   world! 日本語\n東京" * 10], 300)
    tok.save(str(TOKENIZER))
    c = ModelConfig(
        vocab_size=tok.get_vocab_size(),
        d_model=width,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        context_len=64,
        tie_weights=tied,
        rope_theta=23456,
    )
    model = Transformer(c)
    with torch.no_grad():
        model.embed.weight[0].zero_()
        model.embed.weight[1].zero_()
        model.embed.weight[1, :5] = torch.tensor([127, 0.5, -0.5, 1.5, -1.5])
        model.embed.weight[2].fill_(1e-9)
    path = checkpoint("base", "best")
    path.parent.mkdir(parents=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": c.model_dump(),
            "tokenizer": fingerprint(tok),
            "train_config": {},
            "step": 17,
            "optimizer": {},
            "scheduler": {},
            "rng": None,
            "cuda_rng": None,
            "metrics_offset": 0,
            "best": 0,
        },
        path,
    )
    return tok, model


def convert(fmt, precision):
    m = export_model(
        ExportConfig(
            run_id="base",
            which="best",
            export_name="result",
            format=fmt,
            precision=precision,
        )
    )
    path = Path(m["path"])
    assert m == json.loads((path / "manifest.json").read_text()) == list_exports()[0]
    assert m["step"] == 17 and m["artifact_bytes"] == sum(
        p.stat().st_size for p in path.iterdir() if p.name != "manifest.json"
    )
    assert (0.98 if precision == "q4_0" else 0.999) < m["cosine_similarity"] <= 1
    return path, m


def parse_gguf(path):
    raw = path.read_bytes()
    pos = 0

    def read(fmt):
        nonlocal pos
        values = struct.unpack_from("<" + fmt, raw, pos)
        pos += struct.calcsize("<" + fmt)
        return values[0] if len(values) == 1 else values

    def string():
        return read(f"{read('Q')}s").decode()

    def value(tag):
        if tag == 9:
            elem, n = read("IQ")
            return [value(elem) for _ in range(n)]
        return string() if tag == 8 else read({4: "I", 5: "i", 6: "f", 7: "?"}[tag])

    magic, version, count, nmeta = read("4sIQQ")
    assert magic == b"GGUF" and version == 3
    meta = {string(): value(read("I")) for _ in range(nmeta)}
    infos = []
    for _ in range(count):
        name = string()
        dims = [read("Q") for _ in range(read("I"))]
        kind, offset = read("IQ")
        infos.append((name, dims, kind, offset))
    start = (pos + 31) // 32 * 32
    tensors = {}
    for name, dims, kind, offset in infos:
        assert not offset % 32 and start + offset == (pos + 31) // 32 * 32
        assert not any(raw[pos : start + offset])
        size = int(np.prod(dims))
        length = (
            size * {0: 4, 1: 2, 2: 18, 8: 34}[kind] // (32 if kind in (2, 8) else 1)
        )
        pos = start + offset + length
        tensors[name] = (dims, kind, raw[start + offset : pos])
    assert len(raw) == pos
    return meta, tensors


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("precision", ["f32", "f16", "q8_0"])
def test_gguf(corpus, tied, precision):
    tok, model = source(tied)
    path, m = convert("gguf", precision)
    meta, data = parse_gguf(path / "model.gguf")
    assert (
        meta["llama.rope.freq_base"] == 23456
        and meta["llama.attention.head_count_kv"] == 2
    )
    assert meta["tokenizer.ggml.tokens"] == [
        tok.id_to_token(i) for i in range(tok.get_vocab_size())
    ]
    assert meta["tokenizer.ggml.merges"] == [
        " ".join(pair) for pair in json.loads(tok.to_str())["model"]["merges"]
    ]
    assert meta["tokenizer.ggml.token_type"][:7] == [3] * 6 + [1]
    assert meta["general.file_type"] == {"f32": 0, "f16": 1, "q8_0": 7}[precision]
    assert ("output.weight" in data) != tied
    assert m["source_weight_bytes"] == sum(p.nbytes for p in model.parameters())
    assert m["export_weight_bytes"] == sum(len(raw) for _, _, raw in data.values())
    assert data["output_norm.weight"][:2] == ([32], 0)
    q, k, v = model.blocks[0].attn.qkv.weight.detach().split([32, 16, 16])
    for key, x in [("attn_q", q), ("attn_k", k), ("attn_v", v)]:
        dims, kind, raw = data["blk.0." + key + ".weight"]
        assert dims == [32, len(x)]
        if key != "attn_v":
            x = x.view(-1, 8, 32)[:, [0, 4, 1, 5, 2, 6, 3, 7]].reshape(-1, 32)
        if precision == "q8_0":
            assert kind == 8 and len(raw) == 34 * len(x)
            blocks = np.frombuffer(raw, dtype=[("scale", "<f2"), ("q", "i1", 32)])
            scale = x.abs().amax(1).numpy() / 127
            np.testing.assert_array_equal(blocks["scale"], scale.astype("<f2"))
            np.testing.assert_allclose(
                blocks["q"] * blocks["scale"][:, None].astype(float), x, atol=0.001
            )
            emb = data["token_embd.weight"][2]
            assert emb[:34] == bytes(34) and emb[68:102] == bytes(34)
            assert struct.unpack_from("<5b", emb, 36) == (127, 1, -1, 2, -2)
        else:
            assert kind == int(precision == "f16")
            np.testing.assert_array_equal(
                np.frombuffer(raw, "<f2" if kind else "<f4").reshape(x.shape),
                x.half() if kind else x,
            )


def test_q4_gguf(corpus):
    _, model = source()
    path, m = convert("gguf", "q4_0")
    meta, data = parse_gguf(path / "model.gguf")
    assert meta["general.file_type"] == 2
    assert meta["general.quantization_version"] == 2
    assert m["export_weight_bytes"] == sum(len(raw) for _, _, raw in data.values())
    for dims, kind, raw in data.values():
        if len(dims) == 2:
            assert kind == 2 and len(raw) == np.prod(dims) // 32 * 18
        else:
            assert kind == 0
    emb = data["token_embd.weight"][2]
    assert emb[:18] == emb[36:54] == bytes(2) + bytes([0x88]) * 16
    blocks = np.frombuffer(emb, dtype=[("scale", "<f2"), ("packed", "u1", 16)])
    packed = blocks["packed"]
    codes = np.concatenate([packed & 15, packed >> 4], axis=1)
    restored = (codes.astype(float) - 8) * blocks["scale"][:, None]
    expected = model.embed.weight.detach().numpy()
    np.testing.assert_allclose(restored[3:], expected[3:], atol=0.015)
    assert restored[1, 0] == 127


def test_list_gguf_with_modelfile(corpus):
    source()
    path, manifest = convert("gguf", "f16")
    (path / "Modelfile").write_text("FROM ./model.gguf\n")
    assert list_exports() == [manifest]


@pytest.mark.parametrize("precision", ["q8_0", "q4_0"])
def test_width(corpus, precision):
    source(width=24)
    with pytest.raises(ValueError, match="32"):
        convert("gguf", precision)


@pytest.mark.parametrize("tied", [True, False])
def test_int8(corpus, tied):
    tok, model = source(tied)
    path, m = convert("checkpoint", "int8")
    file = path / "model.int8.pt"
    state = torch.load(file, weights_only=True)
    assert state["scales"]["embed.weight"][0] == 1
    assert state["weights"]["embed.weight"][1, :5].tolist() == [127, 1, -1, 2, -2]
    assert ("head.weight" in state["weights"]) != tied
    restored = load_int8_checkpoint(file, tok, "cpu")

    def flat(net):
        return torch.cat([p.detach().flatten().double() for p in net.parameters()])

    x, y = flat(model), flat(restored)
    assert m["max_abs_diff"] == (x - y).abs().max().item()
    assert m["cosine_similarity"] == pytest.approx(
        (x @ y / (x.norm() * y.norm())).item(), abs=1e-12
    )
    state["scales"]["embed.weight"][0] = 0
    torch.save(state, file)
    with pytest.raises(ValueError):
        load_int8_checkpoint(file, tok, "cpu")


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("precision", ["f32", "f16", "bf16"])
def test_hf(corpus, tied, precision):
    source(tied)
    path, m = convert("hf", precision)
    raw = (path / "model.safetensors").read_bytes()
    n = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8 : n + 8])
    assert ("lm_head.weight" in header) != tied
    assert m["export_weight_bytes"] == len(raw) - 8 - n
    assert header["model.embed_tokens.weight"]["dtype"] == precision.upper()
    assert header["__metadata__"] == {"format": "pt"}
    assert not n % 8


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("precision", ["f32", "f16", "bf16"])
def test_hf_offline(corpus, tied, precision):
    hf = pytest.importorskip("transformers")
    tok, model = source(tied)
    path, _ = convert("hf", precision)
    tokenizer = hf.AutoTokenizer.from_pretrained(path, local_files_only=True)
    for text in [
        "Hello  world!",
        " 日本語\n東京",
        "  \n\t",
        *SPECIAL,
        "hello<|user|>東京",
    ]:
        assert tokenizer.encode(text) == tok.encode(text).ids
    loaded = hf.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype="auto"
    )
    assert (
        loaded.dtype
        == {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[
            precision
        ]
    )
    if precision == "f32":
        ids = torch.tensor([[3, 8, 24, 14, 12, 23, 45, 78]])
        torch.testing.assert_close(loaded(ids).logits, model(ids), atol=1e-5, rtol=1e-4)


def test_merged(corpus):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    sft(SFTConfig(lora=LoRAConfig(), max_steps=1), device="cpu")
    merge_adapter_run("sft", "merged")
    assert (
        export_model(
            ExportConfig(
                run_id="merged", export_name="merged", format="hf", precision="f32"
            )
        )["step"]
        == 1
    )


@pytest.mark.parametrize("tiny", [0.0, 1e-10, 0.12345])
@pytest.mark.parametrize("precision", ["q8_0", "q4_0"])
def test_stored_scale_metrics(corpus, tiny, precision):
    source()
    path = checkpoint("base", "best")
    state = torch.load(path, weights_only=True)
    for weight in state["model"].values():
        weight.zero_()
    state["model"]["embed.weight"][0, 0] = tiny
    torch.save(state, path)
    manifest = export_model(
        ExportConfig(
            run_id="base",
            which="best",
            export_name="result",
            format="gguf",
            precision=precision,
        )
    )
    folder = Path(manifest["path"])
    _, data = parse_gguf(folder / "model.gguf")
    scale, value = struct.unpack_from("<eb", data["token_embd.weight"][2])
    if precision == "q4_0":
        value = (value & 15) - 8
    assert manifest["max_abs_diff"] == abs(float(np.float32(tiny)) - scale * value)
    assert manifest["cosine_similarity"] == (0.0 if tiny == 1e-10 else 1.0)


@pytest.mark.parametrize("precision", ["int8", "f32", "f16", "bf16"])
def test_benchmark_offline(corpus, precision, monkeypatch):
    if precision != "int8":
        pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    source()
    _, m = convert("checkpoint" if precision == "int8" else "hf", precision)
    TOKENIZER.unlink()
    cfg = ExportBenchmarkConfig(
        export_name="result", prompt=" 東京 ", chat=True, max_tokens=4
    )
    result = benchmark.benchmark_export(cfg)
    assert result["source"] == {"run_id": "base", "which": "best", "step": 17}
    assert result["device"] == "cpu" and result["chat"]
    for side in ("fp32", "exported"):
        row = result[side]
        assert 1 <= row["generated_tokens"] == len(row["token_ids"]) <= 4
        assert row["load_ms"] >= 0 and row["generate_ms"] > 0
        assert (
            row["tokens_per_second"]
            == row["generated_tokens"] * 1000 / row["generate_ms"]
        )
    comparison = result["comparison"]
    assert (
        comparison["size_ratio"] == m["export_weight_bytes"] / m["source_weight_bytes"]
    )
    assert comparison["cosine_similarity"] == m["cosine_similarity"]
    if precision == "f32":
        assert comparison["exact_match"] and comparison["first_diff_index"] is None
        assert comparison["token_match_rate"] == 1


def test_benchmark_rejects_changed_source_at_same_step(corpus):
    source()
    path, manifest = convert("checkpoint", "int8")
    original = checkpoint("base", "best")
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    state = torch.load(original, weights_only=True)
    state["model"]["norm.weight"][0] += 1
    torch.save(state, original)
    cfg = ExportBenchmarkConfig(export_name="result", prompt="Hello", max_tokens=1)
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        benchmark.benchmark_export(cfg)
    assert manifest["source_sha256"] == digest

    del manifest["source_sha256"]
    (path / "manifest.json").write_text(json.dumps(manifest))
    assert list_exports() == [manifest | {"source_sha256": None}]
    assert benchmark.benchmark_export(cfg)["source"]["step"] == manifest["step"]


@pytest.mark.parametrize("chat", [True, False])
def test_benchmark_context_and_eos(corpus, chat, monkeypatch):
    from small_llm.tokenizer import EOS

    tok, _ = source()
    convert("checkpoint", "int8")
    prompt = " Hello "
    ids = benchmark.prompt_ids(tok, prompt, chat)
    cfg = ExportBenchmarkConfig(
        export_name="result", prompt=prompt, chat=chat, max_tokens=64 - len(ids)
    )
    with pytest.raises(ValueError, match="context_len"):
        benchmark.benchmark_export(
            cfg.model_copy(update={"max_tokens": cfg.max_tokens + 1})
        )
    monkeypatch.setattr(benchmark, "perf_counter", lambda: 1)
    seen = []

    def predict_eos(model, inputs, cache):
        seen.append(inputs[0].tolist())
        logits = torch.zeros(1, 1, model.config.vocab_size)
        logits[0, 0, EOS] = 1
        return logits

    monkeypatch.setattr(Transformer, "forward", predict_eos)
    result = benchmark.benchmark_export(cfg)
    assert result["fp32"]["text"] == "" and result["fp32"]["token_ids"] == [EOS]
    assert result["fp32"]["tokens_per_second"] is None
    assert seen == [ids, ids]
    assert result["exported"]["token_ids"] == [EOS]
    assert result["comparison"]["exact_match"]
    m = benchmark.read_export("result")
    shorter = benchmark._compare([3], [3, EOS], m)
    assert shorter["first_diff_index"] == 1
    assert shorter["token_match_rate"] == 0.5
    assert not shorter["exact_match"]
    assert benchmark._compare([EOS], [3, EOS], m)["first_diff_index"] == 0


def test_export_sampling_and_utf8(corpus, monkeypatch):
    from small_llm import generate
    from small_llm.config import GenerateConfig
    from small_llm.tokenizer import EOS

    cfg = GenerateConfig(top_p=1e-100)
    token, top = generate.sample(torch.tensor([1000.0, -1000.0]), [], cfg)
    assert token == 0 and [x["probability"] for x in top] == [1, 0]
    ids = corpus.encode("東").ids
    assert len(ids) == 3
    for hf in (False, True):

        def samples(*args):
            for t in [*ids, ids[0], EOS]:
                yield t, [{"id": t, "probability": 1.0}]

        monkeypatch.setattr(
            generate, "hf_export_ids" if hf else "generate_ids", samples
        )
        parts = list(generate.generate(None, corpus, [1], cfg, hf=hf))
        assert [p["id"] for p in parts] == [*ids, ids[0], None]
        assert "".join(p["text"] for p in parts) == "東�"
        assert parts[-1] == {"id": None, "text": "�", "top": []}
        assert parts[0]["top"][0]["token"] == corpus.id_to_token(ids[0])


@pytest.mark.parametrize("precision", ["q4_0", "q8_0", "f16"])
def test_ollama_guide(corpus, precision):
    source()
    path, _ = convert("gguf", precision)
    manifest = read_export("result", strict_files=True)
    guide = build_ollama_guide(manifest)
    assert read_export("result", strict_files=True) == manifest
    assert guide["precision"] == precision
    assert Path(guide["gguf_path"]) == path.absolute() / "model.gguf"
    assert shlex.split(guide["commands"]["cd"]) == ["cd", str(path.absolute())]
    assert guide["commands"]["create"] == "ollama create result -f Modelfile"
    assert guide["commands"]["run"] == "ollama run result"
    assert guide["commands"]["show"] == "ollama show result"
    for line in [
        "FROM ./model.gguf",
        "PARAMETER num_ctx 64",
        "PARAMETER temperature 0.7",
        "PARAMETER top_p 0.9",
        'PARAMETER stop "<|end|>"',
        "SYSTEM ",
    ]:
        assert line in guide["modelfile"]
    renamed = manifest.model_copy(update={"export_name": "_My---LLM-"})
    assert build_ollama_guide(renamed)["model_tag"] == "small-llm-my-llm"
