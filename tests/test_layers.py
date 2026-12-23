"""Fast tests of each layer on tiny random inputs. No download needed."""

import dataclasses
import json

import pytest
import torch
from safetensors.torch import save_file

from engine.model import (
    Attention,
    ModelConfig,
    RMSNorm,
    apply_rope,
    load_model,
    rope_cos_sin,
)

THETA = 1_000_000.0


def rotate(x, positions):
    cos, sin = rope_cos_sin(torch.tensor(positions), x.shape[-1], THETA)
    return apply_rope(x, cos, sin)


def test_rmsnorm_matches_hand_calculation():
    norm = RMSNorm(2, eps=0.0)
    norm.weight.data = torch.tensor([1.0, 2.0])
    # mean square of (3, 4) is 12.5, so rms = 3.535534
    # (3, 4) / rms = (0.848528, 1.131371), then scale by (1, 2)
    expected = torch.tensor([0.848528, 2.262742])
    torch.testing.assert_close(norm(torch.tensor([3.0, 4.0])), expected)


def test_rope_position_zero_is_identity():
    x = torch.randn(1, 1, 1, 8)
    torch.testing.assert_close(rotate(x, [0]), x)


def test_rope_preserves_length():
    x = torch.randn(1, 2, 5, 8)
    rotated = rotate(x, [0, 1, 10, 100, 1000])
    torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))


def test_rope_dot_product_depends_only_on_distance():
    torch.manual_seed(0)
    q, k = torch.randn(2, 1, 1, 1, 8).unbind(0)

    def score(q_position, k_position):
        return (rotate(q, [q_position]) * rotate(k, [k_position])).sum()

    torch.testing.assert_close(score(7, 3), score(107, 103), atol=1e-4, rtol=0)
    # The distance itself must matter, or a no-op RoPE would pass.
    assert abs(score(7, 3) - score(7, 6)) > 1e-2


def test_rope_pairs_dimension_i_with_i_plus_half():
    # A unit vector in dimension 0 rotates by exactly 1 radian at position 1.
    x = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 1, 4)
    expected = torch.tensor([0.540302, 0.0, 0.841471, 0.0]).view(1, 1, 1, 4)
    torch.testing.assert_close(rotate(x, [1]), expected)


def test_later_tokens_do_not_affect_earlier_logits(tiny_model):
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = tokens.clone()
    changed[0, 4] = 40
    before, after = tiny_model(tokens), tiny_model(changed)
    torch.testing.assert_close(before[:, :4], after[:, :4], atol=0, rtol=0)
    assert not torch.allclose(before[:, 4:], after[:, 4:])


def test_grouped_heads_match_explicitly_copied_heads(tiny_config):
    """GQA must equal ordinary attention whose KV heads are copies."""
    torch.manual_seed(0)
    grouped = Attention(tiny_config)
    full = Attention(
        dataclasses.replace(
            tiny_config, num_key_value_heads=tiny_config.num_attention_heads
        )
    )
    d = tiny_config.head_dim
    state = dict(grouped.state_dict())
    for name in ("k_proj.weight", "k_proj.bias", "v_proj.weight", "v_proj.bias"):
        head0, head1 = state[name].split(d, dim=0)
        # Query heads 0-2 use KV head 0; query heads 3-5 use KV head 1.
        state[name] = torch.cat([head0, head0, head0, head1, head1, head1])
    full.load_state_dict(state)

    x = torch.randn(2, 5, tiny_config.hidden_size)
    cos, sin = rope_cos_sin(torch.arange(5), d, THETA)
    mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    torch.testing.assert_close(grouped(x, cos, sin, mask), full(x, cos, sin, mask))


def test_attention_scores_do_not_overflow_fp16(tiny_config):
    """Regression test: the 1.5B model returned NaN in fp16 on a GPU.

    With d = 8 and every query and key equal to 120, a score is 8 * 120 * 120 =
    115200 before dividing by sqrt(d), and 40729 after. Only the second fits.
    """
    attention = Attention(tiny_config)
    for layer in (attention.q_proj, attention.k_proj):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.constant_(layer.bias, 120.0)
    x = torch.randn(1, 3, tiny_config.hidden_size)
    cos, sin = rope_cos_sin(torch.arange(3), tiny_config.head_dim, THETA)
    mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
    expected = attention(x, cos, sin, mask)
    out = attention.half()(x.half(), cos, sin, mask)
    assert out.isfinite().all()
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0)


# --- loading ---------------------------------------------------------------


@pytest.fixture
def checkpoint(tmp_path, tiny_model):
    """Returns a function that writes a checkpoint, optionally with changes."""

    def write(edit_weights=None, **config_changes):
        weights = {f"model.{k}": v.clone() for k, v in tiny_model.state_dict().items()}
        if edit_weights:
            edit_weights(weights)
        save_file(weights, tmp_path / "model.safetensors")
        config = {
            **dataclasses.asdict(tiny_model.config),
            "model_type": "qwen2",
            "hidden_act": "silu",
            "tie_word_embeddings": True,
            "use_sliding_window": False,
            **config_changes,
        }
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return tmp_path

    return write


def test_load_round_trip(checkpoint, tiny_model):
    loaded = load_model(checkpoint(), device=torch.device("cpu"))
    tokens = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(loaded(tokens), tiny_model(tokens), atol=0, rtol=0)


def test_load_rejects_missing_tensor(checkpoint):
    path = checkpoint(lambda w: w.pop("model.layers.1.self_attn.q_proj.bias"))
    with pytest.raises(RuntimeError, match="Missing key.*layers.1.self_attn.q_proj.bias"):
        load_model(path)


def test_load_rejects_unexpected_tensor(checkpoint):
    path = checkpoint(lambda w: w.update({"model.extra.weight": torch.zeros(1)}))
    with pytest.raises(RuntimeError, match="Unexpected key.*extra.weight"):
        load_model(path)


def test_load_rejects_wrong_shape(checkpoint):
    path = checkpoint(lambda w: w.update({"model.norm.weight": torch.zeros(47)}))
    with pytest.raises(RuntimeError, match="size mismatch for norm.weight"):
        load_model(path)


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "llama"},
        {"tie_word_embeddings": False},
        {"use_sliding_window": True},
        {"rope_scaling": {"type": "yarn"}},
    ],
)
def test_config_rejects_unsupported_variants(checkpoint, change):
    with pytest.raises(ValueError, match="unsupported config"):
        ModelConfig.from_file(checkpoint(**change) / "config.json")
