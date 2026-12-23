"""Shared fixtures and fixed prompts."""

import os
from pathlib import Path

import pytest
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from engine.model import MODEL_FILES, Model, ModelConfig

MODEL_ID = os.environ.get("MINI_INFER_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

PROMPTS = {
    "single_token": "Hello",
    "english": "The capital of France is",
    "code": "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "non_english": "भारत की राजधानी नई दिल्ली है। 中国的首都是北京。",
    "long": " ".join(
        f"Step {i}: add {i * 7} to the total, then compare it with {i * i}."
        for i in range(1, 21)
    ),
}


@pytest.fixture
def tiny_config() -> ModelConfig:
    """Small enough to run in milliseconds, with 3 query heads per KV head."""
    return ModelConfig(
        vocab_size=50,
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
    )


@pytest.fixture
def tiny_model(tiny_config) -> Model:
    torch.manual_seed(0)
    return Model(tiny_config).eval().requires_grad_(False)


@pytest.fixture(scope="session")
def model_dir() -> Path:
    """The real model's files, downloaded on first use."""
    return Path(snapshot_download(MODEL_ID, allow_patterns=MODEL_FILES))


@pytest.fixture(scope="session")
def token_ids(model_dir) -> dict[str, torch.Tensor]:
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return {name: torch.tensor([tokenizer.encode(p).ids]) for name, p in PROMPTS.items()}


@pytest.fixture(scope="session")
def byte_tokenizer() -> Tokenizer:
    """Qwen's kind of tokenizer without merges: every token is one byte."""
    alphabet = sorted(ByteLevel.alphabet())
    tokenizer = Tokenizer(BPE({char: i for i, char in enumerate(alphabet)}, []))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer
