#!/usr/bin/env python3
"""Turn the raw reviews into the published dataset.

Steps: keep Ethiopic and romanised Amharic reviews, tag script and language, mask
personal data (patterns, then a named entity model for person names), derive the
label from the reviewer's stars, merge duplicate texts, and drop reviews that hold
no shared word.
Outputs in data/processed: reviews.csv, privacy_scan.csv, dataset_stats.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from amsent.anonymise import anonymise
from amsent.apps import APP_NAMES, APP_SECTORS
from amsent.names import mask_listed_names, mask_person_names
from amsent.paths import PROCESSED, RAW
from amsent.preprocess import normalise
from amsent.script import is_ethiopic, is_mixed, is_romanised_amharic, is_tigrinya

MASK_WORD = re.compile(r"name|phone|email|url|handle|number")
LABELS = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}


def script_of(text: str) -> str | None:
    if is_ethiopic(text):
        return "mixed" if is_mixed(text) else "ethiopic"
    return "romanised" if is_romanised_amharic(text) else None


def merge_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct text. The most common label wins and ties are dropped,
    so the same text can never sit in both the training and the test fold."""
    rows = []
    for _, group in frame.groupby("key", sort=False):
        ranked = Counter(group["label"]).most_common()
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            continue
        first = group[group["label"] == ranked[0][0]].iloc[0].copy()
        first["copies"] = len(group)
        rows.append(first)
    return pd.DataFrame(rows)


def drop_unshared(data: pd.DataFrame) -> pd.DataFrame:
    """Drop Ethiopic reviews in which no word appears in any other review. These are
    random key presses and lone names, which hold no opinion and may identify someone."""
    words = data["key"].map(lambda key: {w for w in key.split() if not MASK_WORD.fullmatch(w)})
    seen = Counter(word for group in words for word in group)
    shared = words.map(lambda group: any(seen[word] > 1 for word in group))
    return data[shared | (data["script"] == "romanised")]


def label_noise(frame: pd.DataFrame) -> dict:
    """How often do writers of the same text give stars on opposite sides?
    Uses only texts that at least two reviewers wrote, without the neutral stars."""
    polar = frame[(frame["label"] != "neutral") & (frame["script"] != "romanised")]
    groups = polar.groupby("key")["label"].agg(["size", lambda x: x.value_counts().iloc[0]])
    groups.columns = ["size", "majority"]
    repeated = groups[groups["size"] >= 2]
    total = int(repeated["size"].sum())
    return {"repeated_texts": len(repeated), "reviews": total,
            "minority_share": 1 - float(repeated["majority"].sum()) / total}


def main() -> None:
    with open(RAW / "reviews.jsonl", encoding="utf-8") as source:
        raw = pd.DataFrame([json.loads(line) for line in source])
    raw["script"] = raw["text"].map(script_of)
    frame = raw.dropna(subset=["script"]).copy()
    frame["language"] = [
        "tigrinya" if script != "romanised" and is_tigrinya(text) else "amharic"
        for text, script in zip(frame["text"], frame["script"])
    ]
    frame["text"] = frame["text"].str.replace(r"\s+", " ", regex=True).str.strip()

    masked = frame["text"].map(anonymise)
    frame["text"] = [text for text, _ in masked]
    scan = sum((counts for _, counts in masked), Counter())
    frame["text"], scan["NAME (entity model)"] = mask_person_names(frame["text"].tolist())
    # Names found by a check of the output. The list stays in data/raw, unpublished.
    listed = RAW / "missed_names.txt"
    names = listed.read_text(encoding="utf-8").split("\n") if listed.exists() else []
    frame["text"], scan["NAME (second check)"] = mask_listed_names(
        frame["text"].tolist(), [name for name in names if name])

    frame["label"] = frame["stars"].map(LABELS)
    frame["sector"] = frame["app"].map(APP_SECTORS)
    frame["app"] = frame["app"].map(APP_NAMES)
    frame["month"] = frame["date"].str[:7]  # the exact day is not needed
    frame["key"] = frame["text"].map(normalise)
    frame = frame[frame["key"] != ""]
    data = merge_duplicates(frame)
    merged = len(data)
    data = drop_unshared(data)
    data = data.sort_values(["script", "language", "key"]).reset_index(drop=True)
    data.insert(0, "id", [f"R{i:05d}" for i in range(1, len(data) + 1)])

    columns = ["id", "text", "label", "stars", "language", "script", "app", "sector", "month", "copies"]
    data[columns].to_csv(PROCESSED / "reviews.csv", index=False, encoding="utf-8")
    pd.Series(scan, name="masked").rename_axis("type").to_csv(PROCESSED / "privacy_scan.csv")

    stats = {"raw_reviews": len(raw), "kept_reviews": len(frame), "distinct_reviews": merged,
             "dropped_without_shared_words": merged - len(data), "published_reviews": len(data),
             "first_date": raw["date"].min(), "last_date": raw["date"].max(),
             "label_noise": label_noise(frame)}
    (PROCESSED / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats["label_noise"])
    print(f"raw reviews {len(raw)}, kept {len(frame)}, distinct {len(data)}")
    print(f"dates {raw['date'].min()} to {raw['date'].max()}")
    print(dict(scan))
    print(data.groupby(["language", "script", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
