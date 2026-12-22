"""Approximate romanisation of Ethiopic text in the informal style used online.

Used to create training copies that look like Latin-script Amharic reviews
(ሰላም -> selam). It is a spelling heuristic, not a linguistic standard.
"""
_VOWELS = ["e", "u", "i", "a", "e", "", "o"]
_CONSONANTS = {
    "ለ": "l", "መ": "m", "ረ": "r", "ሰ": "s", "ሸ": "sh", "ቀ": "k", "በ": "b", "ቨ": "v", "ተ": "t",
    "ቸ": "ch", "ነ": "n", "ኘ": "gn", "ከ": "k", "ኸ": "h", "ወ": "w", "ዘ": "z", "ዠ": "zh", "የ": "y",
    "ደ": "d", "ጀ": "j", "ገ": "g", "ጠ": "t", "ጨ": "ch", "ጰ": "p", "ጸ": "ts", "ፈ": "f", "ፐ": "p",
}
_TABLE = {
    chr(ord(base) + i): consonant + vowel
    for base, consonant in _CONSONANTS.items()
    for i, vowel in enumerate(_VOWELS)
}
_TABLE.update(zip("ሀሁሂሃሄህሆ", ["ha", "hu", "hi", "ha", "he", "h", "ho"]))
_TABLE.update(zip("አኡኢኣኤእኦ", ["a", "u", "i", "a", "e", "e", "o"]))
_TABLE.update({
    "ሏ": "lua", "ሟ": "mua", "ሯ": "rua", "ሷ": "sua", "ሿ": "shua", "ቋ": "kua", "ቧ": "bua", "ቷ": "tua",
    "ቿ": "chua", "ኗ": "nua", "ኟ": "gnua", "ኳ": "kua", "ዟ": "zua", "ዷ": "dua", "ጇ": "jua", "ጓ": "gua",
    "ጧ": "tua", "ጯ": "chua", "ፏ": "fua",
})


def romanise(normalised_text: str) -> str:
    """Romanise text that `preprocess.normalise` has already cleaned."""
    return "".join(_TABLE.get(ch, ch) for ch in normalised_text)
