#!/usr/bin/env python3
"""Train the two demo models on all labelled Amharic reviews and save them.

The TF-IDF model gets the romanised copies that the ethical audit recommends.
Output: models/tfidf.joblib, models/amharic_bert/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib

from amsent.data import load_reviews, split_parts
from amsent.experiment import AMHARIC_BERT, with_romanised_copies
from amsent.models import TfidfModel, TransformerModel
from amsent.paths import MODELS


def main() -> None:
    core = split_parts(load_reviews())["core"]
    texts, labels = core["text"].tolist(), core["target"].tolist()
    MODELS.mkdir(exist_ok=True)
    joblib.dump(TfidfModel().fit(*with_romanised_copies(texts, labels)), MODELS / "tfidf.joblib")
    print("saved models/tfidf.joblib")
    TransformerModel(AMHARIC_BERT).fit(texts, labels).save(MODELS / "amharic_bert")
    print("saved models/amharic_bert")


if __name__ == "__main__":
    main()
