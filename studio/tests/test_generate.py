import math

import pytest
import torch
from tokenizers import Tokenizer

from small_llm.config import GenerateConfig, ModelConfig
from small_llm.generate import generate, sample
from small_llm.model import Cache, Transformer
from small_llm.tokenizer import BOS, EOS


class Fixed(Transformer):
    def __init__(self, sequence: list[int]) -> None:
        super().__init__(
            ModelConfig(
                d_model=16, n_heads=2, n_layers=1, context_len=6, vocab_size=262
            )
        )
        self.sequence = iter(sequence)

    def forward(self, ids: torch.Tensor, cache: Cache | None = None) -> torch.Tensor:
        logits = torch.zeros(1, 1, 262)
        logits[0, 0, next(self.sequence)] = 100
        return logits


@pytest.mark.parametrize(
    "params",
    [
        {"temperature": -1},
        {"temperature": 1e-50},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_k": -1},
        {"repetition_penalty": 0},
        {"repetition_penalty": 1e-50},
        {"max_tokens": -1},
    ],
)
def test_invalid_sampling(params: dict) -> None:
    with pytest.raises(ValueError):
        GenerateConfig(**params)


def test_generate_sampling_and_stop(corpus: Tokenizer) -> None:
    logits = torch.tensor([0.0, -1.0, 2.0, 1.0])
    assert sample(logits, [], GenerateConfig(top_k=1))[0] == 2
    token, top = sample(logits, [], GenerateConfig(temperature=1e-4))
    assert token == 2 and all(math.isfinite(t["probability"]) for t in top)
    _, top = sample(logits, [], GenerateConfig())
    probs = [t["probability"] for t in top]
    assert (
        len(top) == 4
        and all(map(math.isfinite, probs))
        and probs == sorted(probs, reverse=True)
    )
    assert sample(logits, [2], GenerateConfig(top_k=1, repetition_penalty=3))[0] == 3
    for prompt, limit, seq, expected in [
        ([BOS], 5, [EOS], 0),
        ([BOS], 2, [15, 15], 2),
        ([BOS] * 5, 3, [15], 1),
        ([BOS] * 6, 1, [], 0),
    ]:
        assert (
            len(
                list(
                    generate(
                        Fixed(seq),
                        corpus,
                        prompt,
                        GenerateConfig(max_tokens=limit, top_k=1),
                    )
                )
            )
            == expected
        )


def test_incremental_utf8(corpus: Tokenizer) -> None:
    seq = corpus.encode("a日").ids
    parts = list(generate(Fixed(seq + [EOS]), corpus, [BOS], GenerateConfig(top_k=1)))
    assert "".join(p["text"] for p in parts) == "a日"
