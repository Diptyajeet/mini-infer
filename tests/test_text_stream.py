"""Streamed text must equal the full text and never contain broken characters."""

import pytest
from tokenizers import Tokenizer

from server.text_stream import REPLACEMENT, TextStream

TEXTS = [
    "plain English, with punctuation.",
    "भारत की राजधानी नई दिल्ली है।",
    "中国的首都是北京。",
    "emoji: 🙂 👩‍🚀 🇮🇳 done",
    "  leading spaces\n\n\tand newlines ",
]


def stream(tokenizer, ids):
    text = TextStream(tokenizer)
    return [text.push(i) for i in ids] + [text.finish()]


@pytest.mark.parametrize("text", TEXTS)
def test_pieces_join_to_full_text(byte_tokenizer, text):
    pieces = stream(byte_tokenizer, byte_tokenizer.encode(text).ids)
    assert "".join(pieces) == text
    assert not any(REPLACEMENT in piece for piece in pieces)
    # One token is one byte here, so each piece is one character or empty.
    assert [piece for piece in pieces if piece] == list(text)


def test_generation_cut_inside_a_character(byte_tokenizer):
    ids = byte_tokenizer.encode("ok🙂").ids[:-1]
    pieces = stream(byte_tokenizer, ids)
    assert pieces[:2] == ["o", "k"] and not any(pieces[2:-1])
    assert "".join(pieces) == byte_tokenizer.decode(ids)


def test_invalid_bytes_do_not_block_later_text(byte_tokenizer):
    ids = byte_tokenizer.encode("🙂").ids[:2] + byte_tokenizer.encode("abc").ids
    pieces = stream(byte_tokenizer, ids)
    assert "".join(pieces) == byte_tokenizer.decode(ids)
    assert pieces[2].endswith("a") and pieces[3] == "b"


@pytest.mark.parity
@pytest.mark.parametrize("text", TEXTS)
def test_real_tokenizer(model_dir, text):
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    pieces = stream(tokenizer, tokenizer.encode(text).ids)
    assert "".join(pieces) == text
    assert not any(REPLACEMENT in piece for piece in pieces)
