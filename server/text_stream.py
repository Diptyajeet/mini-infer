"""Turn a stream of tokens into a stream of complete characters."""

from tokenizers import Tokenizer

REPLACEMENT = "\ufffd"  # what the tokenizer returns for incomplete UTF-8 bytes


class TextStream:
    """Holds tokens back until they form complete characters.

    Qwen's tokens are pieces of UTF-8 bytes, so one Hindi letter or emoji can
    span several tokens. Decoding is plain byte concatenation, so once the text
    ends on a complete character we can emit it and forget its tokens.
    """

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.pending: list[int] = []

    def push(self, token: int) -> str:
        """Add a token. Returns the new text, or "" if it is still incomplete."""
        self.pending.append(token)
        text = self.tokenizer.decode(self.pending)
        if text.endswith(REPLACEMENT):
            return ""
        self.pending.clear()
        return text

    def finish(self) -> str:
        """Return what is left when generation stops, even if it is incomplete."""
        text = self.tokenizer.decode(self.pending)
        self.pending.clear()
        return text
