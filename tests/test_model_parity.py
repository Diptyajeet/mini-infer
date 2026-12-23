"""Compare our logits with transformers on real weights, float32 on CPU.

Set MINI_INFER_TEST_MODEL to test another model, for example the 1.5B one.
"""

import gc

import pytest
import torch

from engine.model import load_model
from tests.conftest import PROMPTS

MAX_LOGIT_DIFF = 1e-3

pytestmark = pytest.mark.parity


@pytest.fixture(scope="module")
def reference_logits(model_dir, token_ids) -> dict[str, torch.Tensor]:
    """Run transformers, keep only its logits, and free it before ours loads."""
    from transformers import AutoModelForCausalLM

    reference = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    reference.eval()
    with torch.inference_mode():
        logits = {
            name: reference(ids, use_cache=False).logits for name, ids in token_ids.items()
        }
    del reference
    gc.collect()
    return logits


@pytest.fixture(scope="module")
def our_model(model_dir, reference_logits):
    # Depending on reference_logits guarantees that transformers ran first.
    return load_model(model_dir, device=torch.device("cpu"), dtype=torch.float32)


@pytest.mark.parametrize("name", PROMPTS)
def test_logits_match_transformers(name, our_model, reference_logits, token_ids):
    with torch.inference_mode():
        ours = our_model(token_ids[name])
    expected = reference_logits[name]
    assert expected.dtype == ours.dtype == torch.float32
    assert ours.shape == expected.shape

    diff = (ours - expected).abs().max().item()
    same_top = (ours.argmax(-1) == expected.argmax(-1)).all().item()
    print(
        f"\n{name}: {ours.shape[1]} tokens, max |diff| = {diff:.2e}, "
        f"largest |logit| = {expected.abs().max().item():.1f}, same top token: {same_top}"
    )
    assert diff <= MAX_LOGIT_DIFF
    assert same_top
