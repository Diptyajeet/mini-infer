"""Int8 weight-only quantization with one scale per output channel."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def quantize_per_channel(weight: Tensor) -> tuple[Tensor, Tensor]:
    """(out, in) weight -> int8 weight of the same shape and (out,) scales.

    weight is approximately q * scale, and off by at most scale / 2. Zero maps
    to zero exactly, so no offset has to be stored.
    """
    weight = weight.float()
    scale = weight.abs().amax(dim=1) / 127
    # A row of zeros would divide by zero. Any scale represents it exactly.
    scale = torch.where(scale == 0, 1.0, scale)
    # The largest weight maps to 127 or -127. The clamp guards against rounding
    # in the division pushing it past that.
    q = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q, scale


class Int8Linear(nn.Module):
    """A linear layer that stores its weight as int8.

    Every call converts the weight back to the input's dtype. That costs time,
    but only one layer at a time is ever held in floating point.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        q, scale = quantize_per_channel(linear.weight.detach())
        self.register_buffer("weight", q)
        self.register_buffer("scale", scale)
        # Biases are tiny, so there is nothing to gain by quantizing them.
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())

    def forward(self, x: Tensor) -> Tensor:
        # Scale the weight before the product. Multiplying by the raw integers
        # (up to 127) first could overflow fp16, whose largest value is 65504.
        weight = self.weight.to(x.dtype) * self.scale.to(x.dtype)[:, None]
        return F.linear(x, weight, self.bias)


def quantize_model(model: nn.Module) -> nn.Module:
    """Replace every nn.Linear in place, one at a time to limit memory use.

    The embedding stays as it is. In Qwen2.5 it is also the output head.
    """
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, Int8Linear(child))
    return model


def weight_bytes(model: nn.Module) -> int:
    """Memory held by all weights, quantized or not."""
    return sum(t.nbytes for t in [*model.parameters(), *model.buffers()])
