"""Token counting with optional tiktoken support and a calibrated stdlib fallback."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

try:
    import tiktoken  # type: ignore
except ImportError:
    tiktoken = None  # type: ignore

# Splits code/prose into rough BPE-like subword chunks
_TOKEN_CHUNK_RE = re.compile(
    r"[A-Za-z]+|\d+|[^\sA-Za-z\d]+|\s+"
)


class TokenCounter:
    """Fast, deterministic token counter with tiktoken acceleration when available."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoder: Optional[Any] = None
        if tiktoken is not None:
            try:
                self._encoder = tiktoken.get_encoding(encoding_name)
            except Exception:
                self._encoder = None

    @property
    def using_tiktoken(self) -> bool:
        return self._encoder is not None

    def count_text(self, text: str) -> int:
        """Count tokens in a raw string."""
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text, disallowed_special=()))

        # Calibrated BPE-like fallback: handles code punctuation and long identifiers
        tokens = 0
        for chunk in _TOKEN_CHUNK_RE.findall(text):
            if chunk.isspace():
                # Spaces are usually merged into adjacent tokens; newlines cost ~1
                tokens += chunk.count("\n")
                if len(chunk) > 4:
                    tokens += len(chunk) // 4
            elif chunk.isalpha():
                # Average English/code word ~1 token up to 6 chars, then ~1 per 4 chars
                tokens += 1 if len(chunk) <= 6 else math.ceil(len(chunk) / 4.2)
            elif chunk.isdigit():
                tokens += math.ceil(len(chunk) / 3.0)
            else:
                # Punctuation/operators: dense in JSON/code
                tokens += math.ceil(len(chunk) / 1.8)
        return max(1, tokens)

    def count_message(self, message: Dict[str, Any]) -> int:
        """Estimate token count for a single OpenAI/Anthropic style message."""
        total = 4  # Message framing overhead
        content = message.get("content")
        if isinstance(content, str):
            total += self.count_text(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    if "text" in block:
                        total += self.count_text(str(block["text"]))
                    elif "content" in block:
                        total += self.count_text(str(block["content"]))
                    else:
                        total += self.count_text(json.dumps(block, ensure_ascii=False))
                else:
                    total += self.count_text(str(block))
        if message.get("tool_calls"):
            total += self.count_text(json.dumps(message["tool_calls"], ensure_ascii=False))
        if message.get("name"):
            total += self.count_text(str(message["name"])) + 1
        return total

    def count_messages(self, messages: List[Dict[str, Any]]) -> int:
        return sum(self.count_message(m) for m in messages) + 3


_DEFAULT_COUNTER = TokenCounter()


def count_tokens(text: str) -> int:
    return _DEFAULT_COUNTER.count_text(text)
