"""Optional local Sanskrit parser hints for sandhi/compound splitting.

Uses sanskrit-parser when installed. Hints are advisory: the parser can
over/under-generate, so prompts tell the model to reject a bad split.
Absence/failure returns no hints and never blocks generation.
"""
from __future__ import annotations

import logging
import threading

from .prompts import source_tokens

_LOCK = threading.Lock()
_PARSER = None
_FAILED = False
_CACHE: dict[str, str] = {}


def _parser():
    global _PARSER, _FAILED
    if _PARSER is not None or _FAILED:
        return _PARSER
    try:
        from sanskrit_parser import Parser
        _PARSER = Parser(input_encoding="devanagari",
                         output_encoding="devanagari", score=False)
    except Exception:
        _FAILED = True
    return _PARSER


def parser_hints(text: str, min_chars: int = 10, max_hints: int = 8) -> str:
    """Return 'token -> part + part' lines for long tokens, or ''."""
    tokens = [t for t in dict.fromkeys(source_tokens(text))
              if len(t) >= min_chars][:max_hints]
    if not tokens:
        return ""
    hints = []
    with _LOCK:
        parser = _parser()
        if parser is None:
            return ""
        for token in tokens:
            if token not in _CACHE:
                try:
                    logging.disable(logging.CRITICAL)
                    splits = parser.split(token, limit=1, pre_segmented=True)
                    parts = []
                    if splits:
                        parts = [str(p.transcoded("devanagari", False))
                                 for p in splits[0].split]
                    _CACHE[token] = (
                        f"{token} -> {' + '.join(parts)}"
                        if len(parts) > 1 else "")
                except Exception:
                    _CACHE[token] = ""
                finally:
                    logging.disable(logging.NOTSET)
            if _CACHE[token]:
                hints.append(_CACHE[token])
    return "\n".join(hints)
