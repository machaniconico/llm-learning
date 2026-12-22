import pytest
import torch

from small_llm.config import PRESETS, ModelConfig
from small_llm.model import RMSNorm, Transformer, estimate, parameter_count


@pytest.mark.parametrize(
    "field,value",
    [
        ("d_model", 383),
        ("n_heads", 4),
        ("n_kv_heads", 0),
        ("d_model", 390),
        ("context_len", 0),
    ],
)
def test_config_rejects_invalid_dimensions(field: str, value: int) -> None:
    assert set(PRESETS) == {"nano", "micro", "small", "medium"}
    for c in PRESETS.values():
        ModelConfig.model_validate(c.model_dump())
    with pytest.raises(ValueError, match="head_dim" if value == 390 else field):
        ModelConfig(
            **{field: value, "n_kv_heads": 3} if field == "n_heads" else {field: value}
        )


@pytest.mark.parametrize("name", ["nano", "micro"])
@pytest.mark.parametrize("tied", [True, False])
def test_model_forward_backward(name: str, tied: bool) -> None:
    c = PRESETS[name].model_copy(update={"vocab_size": 32, "tie_weights": tied})
    model = Transformer(c)
    assert (model.embed.weight is model.head.weight) == tied
    base = estimate(c.model_copy(update={"tie_weights": True}))["parameters"]
    assert parameter_count(model) == base + (0 if tied else 32 * c.d_model)
    assert RMSNorm(8)(torch.zeros(3, 8)).eq(0).all()
    for length in (1, c.context_len):
        model.zero_grad()
        logits = model(torch.randint(32, (1, length)))
        assert logits.shape == (1, length, 32) and logits.isfinite().all()
        logits.square().mean().backward()
        block = model.blocks[0]
        for layer in (block.before_attn, block.attn.qkv, block.ff.up):
            grad = layer.weight.grad
            assert grad.isfinite().all() and grad.abs().sum() > 0


@pytest.mark.parametrize("prefill", [1, 4])
@torch.no_grad()
def test_kv_cache_matches_full_forward(prefill: int) -> None:
    model = Transformer(
        ModelConfig(d_model=32, n_heads=4, n_layers=2, context_len=9, vocab_size=16)
    ).eval()
    ids = torch.arange(9)[None, :]
    cache = []
    pieces = [model(ids[:, :prefill], cache)]
    for i in range(prefill, 9):
        pieces.append(model(ids[:, i : i + 1], cache))
    torch.testing.assert_close(torch.cat(pieces, 1), model(ids), atol=1e-4, rtol=0)
    with pytest.raises(ValueError, match="context_len"):
        model(ids[:, :1], cache)
    with pytest.raises(ValueError, match="context_len"):
        model(torch.zeros((1, 10), dtype=torch.long))
