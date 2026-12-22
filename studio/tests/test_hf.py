import json
import socket
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from small_llm import train_hf as hf
from small_llm.config import RUNS, HFGenerateConfig, HFSFTConfig
from small_llm.hf_generate import hf_generate, load_hf_adapter, stream_hf
from small_llm.tokenizer import EOS, SPECIAL

CHAT = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "日"}]


@pytest.fixture
def tiny(corpus, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def offline(*args, **kwargs):
        pytest.fail("unexpected network connection")

    monkeypatch.setattr(socket.socket, "connect", offline)
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    path = Path("base")
    tok = PreTrainedTokenizerFast(
        tokenizer_object=corpus, eos_token=SPECIAL[EOS], pad_token=SPECIAL[EOS]
    )
    tok.chat_template = (
        "{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + eos_token }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
    )
    tok.save_pretrained(path)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
            eos_token_id=EOS,
            pad_token_id=EOS,
            bos_token_id=1,
            tie_word_embeddings=True,
        )
    )
    model.save_pretrained(path)
    cfg = HFSFTConfig(model=path, max_steps=1, batch_size=1)
    cfg.dataset.write_text((json.dumps({"messages": CHAT}) + "\n") * 2)
    return tok, cfg


def test_real_hf_roundtrip(tiny):
    _, cfg = tiny
    hf.hf_sft(cfg, device="cpu")
    root = RUNS / cfg.run_id
    row = json.loads((root / "metrics.jsonl").read_text())
    assert row["trainable_params"] > 0 and row["val_loss"] > 0
    from safetensors.torch import load_file

    file = root / "adapter/adapter_model.safetensors"
    assert any(v.count_nonzero() for k, v in load_file(file).items() if "lora_B" in k)
    gen = HFGenerateConfig(max_tokens=2, top_k=1)
    events = list(hf_generate("Q", gen, "cpu"))
    assert all(e["top"] == [] for e in events)
    with pytest.raises(ValueError, match="exists"):
        hf.hf_sft(cfg, device="cpu")
    base = cfg.model / "config.json"
    content = base.read_bytes()
    base.write_bytes(content + b" ")
    with pytest.raises(ValueError, match="base"):
        load_hf_adapter(gen, "cpu")
    base.write_bytes(content)
    file.write_bytes(b"broken")
    with pytest.raises(ValueError, match="adapter"):
        load_hf_adapter(gen, "cpu")


def test_hf_labels(tiny):
    tok, _ = tiny
    length = len(hf.chat_ids(tok, CHAT, False))
    x, y = hf.encode_hf_chat(tok, CHAT, length)
    target = tok.encode("日") + [EOS]
    assert y.tolist() == [-100] * (length - len(target)) + target
    longer = hf.encode_hf_chat(tok, CHAT * 2, 64)
    batch = hf.collate([(x, y), longer], EOS, "cpu")
    assert (batch["input_ids"][0, length - 1 :] == EOS).all()
    assert batch["attention_mask"][0].sum() == length
    assert (
        batch["labels"][0, length - 1] == EOS
        and (batch["labels"][0, length:] == -100).all()
    )
    assert (longer[1] != -100).sum() == 2 * len(target)
    for messages, limit in [(CHAT, length - 1), (CHAT[:1], length), ([], length)]:
        with pytest.raises(ValueError):
            hf.encode_hf_chat(tok, messages, limit)
    for template in [None, tok.chat_template.replace("<|assistant|>", "wrong")]:
        tok.chat_template = template
        with pytest.raises(ValueError):
            hf.encode_hf_chat(tok, CHAT, 64)


def test_stream_limits_and_bytes(tiny):
    tok, _ = tiny
    cfg = HFGenerateConfig(top_k=1, max_tokens=5)
    length = len(hf.chat_ids(tok, CHAT[:1], True))

    class Fixed:
        device = "cpu"
        config = SimpleNamespace(max_position_embeddings=length + 5)

        def __call__(self, input_ids, cache, use_cache):
            if cache:
                assert input_ids.size(1) == 1
            logits = torch.zeros(1, 1, len(tok))
            logits[0, 0, next(self.ids)] = 10
            return SimpleNamespace(logits=logits, cache=True)

    model = Fixed()
    model.ids = iter([EOS, *tok.encode("日"), EOS])
    assert not list(stream_hf(model, tok, "Q", HFGenerateConfig(max_tokens=0)))
    assert not list(stream_hf(model, tok, "Q", cfg))
    events = list(stream_hf(model, tok, "Q", cfg))
    assert len(events) == 3 and "".join(e["text"] for e in events) == "日"
    model.config.max_position_embeddings = length
    assert not list(stream_hf(model, tok, "Q", cfg))
    with pytest.raises(ValueError, match="prompt"):
        list(stream_hf(model, tok, "QQ", cfg))


def test_hf_stop_and_staging(tiny, monkeypatch):
    _, cfg = tiny
    stop = Event()
    stop.set()
    hf.hf_sft(cfg, stop, "cpu")
    root = RUNS / cfg.run_id
    assert not (root / "adapter").exists()
    stop.clear()
    original = hf.update

    def interrupt(*args):
        original(*args)
        stop.set()

    monkeypatch.setattr(hf, "update", interrupt)
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("disk")

        patch.setattr(Path, "rename", fail)
        with pytest.raises(OSError, match="disk"):
            hf.hf_sft(cfg, device="cpu")
    assert not (root / "adapter").exists()
    stop.clear()
    hf.hf_sft(cfg.model_copy(update={"max_steps": 2}), stop, "cpu")
    assert (root / "adapter").is_dir()
    assert json.loads((root / "metrics.jsonl").read_text())["step"] == 1


def test_invalid_hf(tiny):
    _, cfg = tiny
    with pytest.raises(ValueError, match="target"):
        hf.hf_sft(
            cfg.model_copy(update={"targets": ("q_proj", "missing")}), device="cpu"
        )
    cfg.dataset.write_text(json.dumps({"messages": CHAT}))
    with pytest.raises(ValueError, match="two"):
        hf.hf_sft(cfg, device="cpu")


def test_missing_extra(monkeypatch):
    with pytest.raises(ValueError):
        HFSFTConfig(model="base", resume=True)
    monkeypatch.setitem(sys.modules, "peft", None)
    with pytest.raises(RuntimeError, match="--extra hf"):
        hf.hf_sft(HFSFTConfig(model="base"))
    with pytest.raises(RuntimeError, match="--extra hf"):
        list(hf_generate("hi", HFGenerateConfig()))


@pytest.mark.parametrize(
    "invalid",
    [
        {"targets": []},
        {"targets": ["q_proj", "q_proj"]},
        {"targets": [" "]},
        {"rank": 0},
        {"alpha": 0},
        {"dropout": 1},
        {"dropout": -0.1},
        {"max_length": 0},
    ],
)
def test_hf_config(invalid):
    with pytest.raises(ValueError):
        HFSFTConfig(model="base", **invalid)


def test_hf_requires_safe_local_weights(tiny):
    _, cfg = tiny
    weights = cfg.model / "model.safetensors"
    weights.rename(cfg.model / "pytorch_model.bin")
    with pytest.raises(ValueError, match="safetensors"):
        hf.hf_sft(cfg, device="cpu")
    with pytest.raises(FileNotFoundError):
        hf.load_base(Path("remote/model"), "cpu")
