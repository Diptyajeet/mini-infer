"""Preallocated storage for the keys and values of earlier tokens."""

import torch
from torch import Tensor

from engine.model import ModelConfig


class KVCache:
    """Keys and values of every layer, for up to max_len tokens per row.

    Each row holds one sequence and has its own length. Data beyond a row's
    length is meaningless; the model's mask hides it.

    During a forward pass each layer calls update(); the model then calls
    advance() once, so every layer writes to the same positions.
    """

    def __init__(
        self,
        config: ModelConfig,
        batch_size: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        # (layers, B, KV heads, max_len, head dim)
        shape = (
            config.num_hidden_layers,
            batch_size,
            config.num_key_value_heads,
            max_len,
            config.head_dim,
        )
        self.keys = torch.zeros(shape, device=device, dtype=dtype)
        self.values = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        # Tokens stored in each row; also the position of its next token. Kept
        # on the CPU, because Python code reads it at every step.
        self.lengths = torch.zeros(batch_size, dtype=torch.long)

    @property
    def length(self) -> int:
        """Tokens stored in the longest row."""
        return int(self.lengths.max())

    def rows(self, start: int, stop: int) -> "KVCache":
        """A cache for rows start to stop. It shares memory with this one, so
        everything written to it, including lengths, is written here too."""
        view = object.__new__(KVCache)
        view.keys = self.keys[:, start:stop]
        view.values = self.values[:, start:stop]
        view.lengths = self.lengths[start:stop]
        view.max_len = self.max_len
        return view

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write k and v, shaped (B, KV heads, T, d), after each row's tokens.

        Returns this layer's keys and values up to the end of the longest row.
        They are views into the cache, not copies.
        """
        B, _, T, _ = k.shape
        end = self.length + T
        if end > self.max_len:
            raise ValueError(f"cache is full: need {end} positions, have {self.max_len}")
        # Row b writes its T tokens to columns lengths[b], lengths[b] + 1, ...
        row = torch.arange(B)[:, None].to(k.device)
        column = (self.lengths[:, None] + torch.arange(T)).to(k.device)
        # Indexing with (row, :, column) puts the head dimension after T.
        self.keys[layer][row, :, column] = k.transpose(1, 2)
        self.values[layer][row, :, column] = v.transpose(1, 2)
        return self.keys[layer, :, :, :end], self.values[layer, :, :, :end]

    def advance(self, num_tokens: int) -> None:
        """Mark num_tokens more as stored in every row, once all layers wrote them."""
        self.lengths += num_tokens

    def truncate(self, length: int) -> None:
        """Keep at most the first length tokens of every row.

        Nothing is erased: the mask hides columns beyond a row's length, and the
        next tokens overwrite them.
        """
        self.lengths.clamp_(max=length)

    def move(self, source: int, target: int) -> None:
        """Move one row's sequence over another's, leaving the source empty."""
        n = int(self.lengths[source])
        self.keys[:, target, :, :n] = self.keys[:, source, :, :n]
        self.values[:, target, :, :n] = self.values[:, source, :, :n]
        self.lengths[target] = n
        self.clear(source)

    def clear(self, row: int) -> None:
        """Forget one row. Its old data stays in memory but is never visible."""
        self.lengths[row] = 0

    @property
    def num_bytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes
