"""Amharic normalisation, applied to model input only. The dataset keeps the original spelling."""
import re
import unicodedata

# Amharic writes some sounds with more than one letter series. Each series has
# seven vowel forms in consecutive code points, so whole series can be mapped.
_SERIES = {"ሐ": "ሀ", "ኀ": "ሀ", "ሠ": "ሰ", "ዐ": "አ", "ፀ": "ጸ"}
_HOMOPHONES = {
    ord(src) + i: chr(ord(dst) + i) for src, dst in _SERIES.items() for i in range(7)
}
# First and fourth order sound the same in the "h" and glottal series.
_HOMOPHONES.update({ord("ሃ"): "ሀ", ord("ሓ"): "ሀ", ord("ኃ"): "ሀ", ord("ኣ"): "አ", ord("ዓ"): "አ"})

_PUNCTUATION = re.compile(r"[፡።፣፤፥፦፧፨!?,;:\"'“”‘’()\[\]{}<>/\\|*_~`^=+…•–—-]+")
_REPEATS = re.compile(r"(.)\1{2,}", re.DOTALL)
_SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Unify homophone letters, lower-case Latin, shorten repeats, drop punctuation."""
    text = unicodedata.normalize("NFC", text).lower().translate(_HOMOPHONES)
    text = _PUNCTUATION.sub(" ", text)
    text = _REPEATS.sub(r"\1\1", text)
    return _SPACES.sub(" ", text).strip()
