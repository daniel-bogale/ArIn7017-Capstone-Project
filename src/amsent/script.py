"""Script and language checks for Ethiopic (Ge'ez) and romanised Amharic text."""
import re

ETHIOPIC = re.compile(r"[\u1200-\u137f]")
LATIN = re.compile(r"[A-Za-z]")

# Words and letters that are normal in Tigrinya and rare in standard Amharic.
TIGRINYA = re.compile(
    r"(?:^|\s)(?:እዩ|እያ|ኣሎ|ኣለዎ|ኣይ\S+|ዘይ\S+|ናይ|ካብ|ናብ|ምስ|ድማ|ንምንታይ|እንታይ|ጽቡቕ|ፅቡቕ|ብጣዕሚ|"
    r"እዚ|እቲ|ስለዝ\S*|ክትገብ\S*|ኣብ|ግን\sድማ|የብሉን|ይሰርሕ|ኣይሰርሕን)(?=\s|[።፣!?.,]|$)|[ቐ-ቝ]|ኽ[ንብ]"
)

# Frequent romanised Amharic words. English homographs ("new" = ነው) are left out.
ROMANISED = {
    "betam", "btam", "bexam", "arif", "aref", "harif", "konjo", "qonjo", "konjonew",
    "aydelem", "aydelm", "aysera", "ayseram", "aysram", "ayseram", "yeseral", "yiseral", "temechegn",
    "temechign", "temechtognal", "temechitognal", "temechitonal", "amesegnalehu", "ameseginalew",
    "ameseginalehu", "amesgnalew", "egziabher", "egzabher", "selam", "tiru", "tru", "xiru", "gobez",
    "ebakachu", "ebakachihu", "ebakacu", "ebakih", "lemin", "lemn", "lmn", "ayikefetim", "aykefetim",
    "aykeftm", "mnm", "minim", "enante", "ezih", "ahun", "gin", "yemiyasazin", "yasazinal", "leboch",
    "leba", "birr", "yihe", "yhe", "nachihu", "nachu", "nachew", "ewnet", "ayasfeligim", "kelal",
    "fetan", "dess", "yilal", "yelal", "wededkut", "wedjewalehu", "aschegari", "aschegere", "techemari",
}
ROMANISED -= {"birr", "gin"}  # "birr" is in app names, "gin" is English


def ethiopic_letters(text: str) -> int:
    return len(ETHIOPIC.findall(text))


def is_ethiopic(text: str, minimum: int = 3) -> bool:
    return ethiopic_letters(text) >= minimum


def is_tigrinya(text: str) -> bool:
    return bool(TIGRINYA.search(text))


def is_romanised_amharic(text: str) -> bool:
    """True when a Latin-script review holds at least two common Amharic words,
    or one such word in a very short review."""
    if ETHIOPIC.search(text):
        return False
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(word in ROMANISED for word in words)
    return hits >= 2 or (hits == 1 and len(words) <= 4)


def is_mixed(text: str) -> bool:
    """Ethiopic text that also holds a Latin word of two letters or more."""
    return bool(re.search(r"[A-Za-z]{2,}", text))
