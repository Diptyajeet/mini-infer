"""Qwen2.5 in plain PyTorch: config, layers, full model and weight loading.

Shape names used in comments:
    B = batch, T = tokens, D = hidden size, H = query heads,
    K = key/value heads, d = head dimension (D / H), V = vocabulary size,
    S = tokens so far, cached and new, in the longest sequence
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import Tensor, nn

if TYPE_CHECKING:  # only for type hints; kv_cache.py imports this module
    from engine.kv_cache import KVCache

MODEL_FILES = ["config.json", "tokenizer.json", "*.safetensors"]


@dataclass(frozen=True)
class ModelConfig:
    """The fields of config.json that this model uses, under the same names."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.head_dim % 2:
            raise ValueError("RoPE rotates pairs, so the head dimension must be even")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_file(cls, path: Path) -> "ModelConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        # Refuse variants we have not implemented: running them anyway would
        # produce wrong logits without any error.
        supported = {
            "model_type": "qwen2",
            "hidden_act": "silu",
            "tie_word_embeddings": True,
            "use_sliding_window": False,
            "rope_scaling": None,
        }
        for key, expected in supported.items():
            if raw.get(key) != expected:
                raise ValueError(
                    f"unsupported config: {key}={raw.get(key)!r}, expected {expected!r}"
                )
        return cls(**{f.name: raw[f.name] for f in fields(cls)})


class RMSNorm(nn.Module):
    """Divide each vector by its root mean square, then apply a learned scale."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Squaring can overflow fp16, so normalize in float32 and convert back.
        x32 = x.float()
        mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
        return self.weight * (x32 * torch.rsqrt(mean_square + self.eps)).to(x.dtype)


def rope_cos_sin(positions: Tensor, head_dim: int, theta: float) -> tuple[Tensor, Tensor]:
    """Cos and sin of every rotation angle: positions (..., T) -> two (..., T, d/2).

    Pair i rotates by position * theta^(-2i/d): the first pairs turn quickly and
    the last ones slowly, like the hands of a clock.
    """
    exponents = torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim
    frequencies = 1.0 / theta**exponents
    angles = positions.float()[..., None] * frequencies
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each pair of dimensions of x, shaped (B, heads, T, d).

    Qwen pairs dimension i with i + d/2. The RoPE paper pairs neighbours (2i and
    2i+1); both work, but the choice must match the one used in training.
    """
    a, b = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    # The 2D rotation matrix applied to every point (a, b).
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Attention(nn.Module):
    """Causal grouped-query attention: H query heads share K key/value heads."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        # Qwen2 has biases on q, k and v, but not on the output projection.
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=True)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        causal_mask: Tensor,
        cache: "KVCache | None" = None,
        layer: int = 0,
    ) -> Tensor:
        B, T, D = x.shape
        # (B, T, heads * d) -> (B, heads, T, d)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Only q and k are rotated: position affects where we look (the scores),
        # not the content that gets copied (the values).
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Store the new keys and values, and get back those of all S tokens so
        # far. Keys are cached after rotation: their positions never change.
        if cache is not None:
            k, v = cache.update(layer, k, v)

        # Repeat each key/value head for the query heads in its group: K -> H.
        group_size = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)

        # Dividing by sqrt(d) keeps the score variance independent of d, so the
        # softmax does not saturate. Divide before the product: in the 1.5B model
        # the undivided scores exceed 65504, the largest fp16 value.
        scores = (q / self.head_dim**0.5) @ k.transpose(-2, -1)  # (B, H, T, S)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype)

        out = (weights @ v).transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """Feed-forward layer in which one projection gates the other."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """One transformer layer. Each sublayer adds its output to the residual x."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        causal_mask: Tensor,
        cache: "KVCache | None" = None,
        layer: int = 0,
    ) -> Tensor:
        x = x + self.self_attn(
            self.input_layernorm(x), cos, sin, causal_mask, cache, layer
        )
        return x + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    """Token IDs in, next-token logits out.

    Attribute names match the checkpoint's tensor names, so loading needs no
    renaming table.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        token_ids: Tensor,
        cache: "KVCache | None" = None,
        last_only: bool = False,
    ) -> Tensor:
        """(B, T) token IDs -> (B, T, V) logits, or (B, 1, V) with last_only.

        With a cache, token_ids are only the new tokens. They continue the
        sequence already stored in the cache and are added to it.
        """
        B, T = token_ids.shape
        device = token_ids.device
        # Every sequence continues from its own length: (B, T) positions.
        positions = torch.arange(T, device=device).expand(B, T)
        S = T
        if cache is not None:
            positions = positions + cache.lengths.to(device)[:, None]
            S = cache.length + T
        cos, sin = rope_cos_sin(positions, self.config.head_dim, self.config.rope_theta)
        cos, sin = cos[:, None], sin[:, None]  # the same for all heads
        # A token may only see columns up to its own position; True marks the
        # rest. In shorter sequences that also hides the unused part of the
        # cache, which may still hold another request's data.
        columns = torch.arange(S, device=device)
        causal_mask = (columns > positions[..., None])[:, None]  # (B, 1, T, S)

        x = self.embed_tokens(token_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, causal_mask, cache, i)
        if cache is not None:
            cache.advance(T)
        if last_only:
            x = x[:, -1:]  # skip the large vocabulary projection for the rest
        # Weight tying: the embedding matrix is also the output head.
        return F.linear(self.norm(x), self.embed_tokens.weight)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_weights(
    model: Model, model_dir: Path, device: torch.device, dtype: torch.dtype
) -> None:
    """Fill model from the .safetensors files in model_dir.

    Raises if any tensor is missing, unexpected or has the wrong shape.
    """
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    state = {}
    for file in files:
        # Convert one tensor at a time instead of reading the whole file first,
        # which would hold two copies of the weights in memory.
        with safe_open(file, framework="pt") as f:
            for name in f.keys():
                state[name.removeprefix("model.")] = f.get_tensor(name).to(device, dtype)
    # strict checks the names; assign uses these tensors directly, not copies.
    model.load_state_dict(state, strict=True, assign=True)


def find_model_dir(source: str | Path) -> Path:
    """Return a local directory as is; download a Hugging Face repo ID."""
    if Path(source).is_dir():
        return Path(source)
    return Path(snapshot_download(str(source), allow_patterns=MODEL_FILES))


def load_model(
    source: str | Path,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Model:
    """Load a model from a local directory or a Hugging Face repo ID."""
    model_dir = find_model_dir(source)
    config = ModelConfig.from_file(model_dir / "config.json")
    # On the meta device parameters have shapes but no storage, so we do not
    # spend time and memory on random weights that would be overwritten.
    with torch.device("meta"):
        model = Model(config)
    load_weights(model, model_dir, device or pick_device(), dtype)
    return model.eval().requires_grad_(False)
