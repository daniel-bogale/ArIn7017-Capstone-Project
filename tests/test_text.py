from amsent.anonymise import anonymise
from amsent.preprocess import normalise
from amsent.romanise import romanise
from amsent.script import is_ethiopic, is_mixed, is_romanised_amharic, is_tigrinya


def test_homophones_are_unified():
    assert normalise("ሠላም ፀሐይ ዓለም") == normalise("ሰላም ጸሀይ አለም")


def test_repeats_and_punctuation():
    assert normalise("በጣምምምምም አሪፍ!!!") == "በጣምም አሪፍ"


def test_phone_numbers_are_masked():
    for number in ("0911234567", "+251911234567", "0911 23 45 67", "0711-234-567", "911234567"):
        masked, counts = anonymise(f"ደውሉልኝ {number} አመሰግናለሁ")
        assert masked == "ደውሉልኝ [PHONE] አመሰግናለሁ", number
        assert counts["PHONE"] == 1


def test_accounts_mail_and_handles():
    masked, _ = anonymise("1000123456789 abebe@gmail.com @abebe_k https://x.com/a")
    assert masked == "[NUMBER] [EMAIL] [HANDLE] [URL]"


def test_short_numbers_stay():
    assert anonymise("5 ብር 11 ብር 127 2018")[0] == "5 ብር 11 ብር 127 2018"


def test_script_checks():
    assert is_ethiopic("በጣም አሪፍ") and not is_ethiopic("good")
    assert is_mixed("አሪፍ app ነው") and not is_mixed("አሪፍ ነው")
    assert is_tigrinya("ጽቡቕ እዩ") and not is_tigrinya("በጣም ጥሩ ነው")
    assert is_romanised_amharic("betam arif new") and not is_romanised_amharic("very good app")


def test_romanise():
    assert romanise(normalise("ሰላም በጣም አሪፍ")) == "selam betam arif"


def test_name_spans_are_masked():
    from amsent.names import mask_spans
    assert mask_spans("አበበ ከበደ", [(0, 8)]) == "[NAME]"
    text = "ወንድም ሳሙኤል በጣም እናመሰግናለን አሪፍ ነው"
    assert mask_spans(text, [(5, 9)]) == "ወንድም [NAME] በጣም እናመሰግናለን አሪፍ ነው"
