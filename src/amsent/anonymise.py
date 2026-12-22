"""Mask personal data in review text.

Patterns cover Ethiopian phone numbers, e-mail addresses, links, social handles,
long digit strings (account, card, Fayda and transaction numbers) and names that
a writer introduces ("ስሜ ... ይባላል", "my name is ..."). Names in free text need a
named entity model, which `scripts/02_build_dataset.py` adds on top.
"""
import re
from collections import Counter

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("URL", re.compile(r"(?:https?://|www\.|t\.me/)\S+", re.IGNORECASE)),
    ("HANDLE", re.compile(r"(?<!\w)@[A-Za-z0-9_]{4,}")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?251[\s-]?|0)[79]\d(?:[\s-]?\d){7}(?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)[79]\d{8}(?!\d)")),
    ("NUMBER", re.compile(r"(?<!\d)\d(?:[\s-]?\d){7,}(?!\d)")),
    ("NAME", re.compile(r"(?<=ስሜ )[\u1200-\u135a]+(?: [\u1200-\u135a]+)?(?= ይባላል| ነው| እባላለሁ)")),
    ("NAME", re.compile(r"(?<=my name is )[A-Za-z]+(?: [A-Za-z]+)?", re.IGNORECASE)),
]


def anonymise(text: str) -> tuple[str, Counter]:
    """Return the masked text and the number of masks per type."""
    counts: Counter = Counter()
    for label, pattern in PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] += n
    return text, counts
