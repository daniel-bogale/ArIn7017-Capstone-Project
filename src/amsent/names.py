"""Mask person names with a pretrained Amharic named entity model.

Reviewers sometimes sign a public review with their full name. The model misses
some of them and also tags brands and misspelled praise as names, so three rules
sit on top: a low threshold (a missed name costs more than a lost word), a list of
known false alarms, and full masking of very short reviews that hold a name.
"""
NER_MODEL = "rasyosef/bert-medium-amharic-finetuned-ner"
MIN_SCORE = 0.40
SHORT_REVIEW_WORDS = 4
# Found by reading every span the model tagged in this dataset.
FALSE_ALARMS = ("ራይድ", "አሪፈ", "ሀሪፈ", "ሃሪፈ", "ደረሠኝ", "ቶሎ", "ሲስተሙ", "ማሻ", "ሱብሓን", "ደሰየሚል", "ገላግሌ",
                "🇪🇹", "ካብ", "ዘይምሕ", "ያራዳ", "አዶቤ", "ዳሺባክ", "አዲሱ")


def person_spans(entities: list[dict], text: str) -> list[tuple[int, int]]:
    return [(e["start"], e["end"]) for e in entities
            if e["entity_group"].upper().startswith("PER") and e["score"] >= MIN_SCORE
            and not text[e["start"]:e["end"]].startswith(FALSE_ALARMS)]


def mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if spans and len(text.split()) <= SHORT_REVIEW_WORDS:
        return "[NAME]"
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + "[NAME]" + text[end:]
    return text


def mask_listed_names(texts: list[str], names: list[str]) -> tuple[list[str], int]:
    """Second pass for names the model missed. A review that is only a name becomes
    [NAME]. In longer reviews, full names and names in Latin letters are replaced
    where they stand. Single Amharic names are not, because many are also common words."""
    masked, total = [], 0
    for text in texts:
        for name in names:
            whole = text.strip(" .።!") == name
            if whole or ((" " in name or name.isascii()) and name in text):
                text, total = ("[NAME]" if whole else text.replace(name, "[NAME]")), total + 1
        masked.append(text)
    return masked, total


def mask_person_names(texts: list[str]) -> tuple[list[str], int]:
    """Replace person names with [NAME]. Returns the texts and the number of spans."""
    from transformers import pipeline

    tagger = pipeline("token-classification", model=NER_MODEL, aggregation_strategy="first")
    spans = [person_spans(entities, text) for text, entities in zip(texts, tagger(texts, batch_size=32))]
    return [mask_spans(t, s) for t, s in zip(texts, spans)], sum(map(len, spans))
