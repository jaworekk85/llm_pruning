"""Free-text short answers scored against alias sets (``alias_match_v1``).

Follows the answer normalization of the SOCRATES evaluation (Yang et al., Findings
ACL 2025; code google-deepmind/latent-multi-hop-reasoning, Apache-2.0), reimplemented,
not vendored: Unicode compatibility decomposition with combining marks removed
(approximates ``unidecode``), lowercase, punctuation and symbols to spaces, articles
removed, whitespace collapsed; an answer is correct when any normalized alias occurs
as a whole-word span of the normalized **first nonempty output line**. Containment is
lenient (a list of candidates can match); callers report malformed rates and may
add stricter readouts.
"""
from __future__ import annotations

import re
import unicodedata

PARSER_ID = "alias_match_v1"
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")


def normalize_answer(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Answer text must be a string")
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    spaced = "".join(" " if unicodedata.category(ch)[0] in "PSZC" else ch for ch in stripped)
    return " ".join(_ARTICLES.sub(" ", spaced).split())


def first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def extract_short_answer(text: str) -> str | None:
    """The answer text handed to a staged second step: the first nonempty line without
    blank markers, wrapping quotes or a terminal period; None if nothing is left."""
    if not isinstance(text, str):
        return None
    line = first_line(text).replace("___", " ")
    line = " ".join(line.split()).strip(" \"'`*:").removesuffix(".").strip()
    return line if normalize_answer(line) else None


def validate_aliases(aliases) -> tuple[str, ...]:
    if isinstance(aliases, (str, bytes)) or not isinstance(aliases, (list, tuple)) or not aliases:
        raise ValueError("Aliases must be a nonempty list of strings")
    if any(not isinstance(alias, str) or not normalize_answer(alias) for alias in aliases):
        raise ValueError("Every alias must be a string with a nonempty normalized form")
    return tuple(aliases)


def alias_match(output: str, aliases) -> bool:
    """Whole-word match of any normalized alias in the normalized first output line."""
    line = normalize_answer(first_line(output)) if isinstance(output, str) else ""
    if not line:
        return False
    padded = f" {line} "
    return any(f" {normalize_answer(alias)} " in padded for alias in validate_aliases(aliases))
