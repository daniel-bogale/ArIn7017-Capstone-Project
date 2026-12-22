"""Five-fold cross-validation that saves every prediction the report needs."""
import time
from collections.abc import Callable

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .audit import counterfactual_sentences
from .data import load_reviews, split_parts
from .models import Majority, TfidfModel, TransformerModel
from .paths import OUTPUTS
from .preprocess import normalise
from .romanise import romanise

FOLDS = 5
SEED = 42


def with_romanised_copies(texts, labels):
    """Mitigation for the script gap: add a Latin-script copy of each training review."""
    texts, labels = list(texts), list(labels)
    return texts + [romanise(normalise(t)) for t in texts], labels + labels


def cross_validate(build: Callable[[int], object], texts, labels, extra: dict[str, list[str]],
                   augment=None, log=print) -> dict[str, np.ndarray]:
    """build(seed) returns an unfitted model.

    Returns out_of_fold (score from the one model that did not see the review),
    in_training (score from one model that did see it) and, for every extra
    text set, the mean score over the five fold models.
    """
    texts, labels = list(texts), np.asarray(labels)
    out_of_fold, in_training = np.zeros(len(texts)), np.zeros(len(texts))
    extra_scores = {name: np.zeros(len(items)) for name, items in extra.items()}
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(texts, labels))
    for fold, (train, test) in enumerate(folds):
        x, y = [texts[i] for i in train], labels[train]
        if augment:
            x, y = augment(x, y)
        model = build(SEED + fold).fit(x, np.asarray(y))
        out_of_fold[test] = model.predict_proba([texts[i] for i in test])
        seen = folds[fold - 1][1]  # the previous test fold is part of this training set
        in_training[seen] = model.predict_proba([texts[i] for i in seen])
        for name, items in extra.items():
            extra_scores[name] += model.predict_proba(items) / FOLDS
        log(f"  fold {fold + 1}/{FOLDS} done")
        del model
    return {"out_of_fold": out_of_fold, "in_training": in_training, **extra_scores}


AMHARIC_BERT = "rasyosef/bert-medium-amharic"

EXPERIMENTS = {
    "majority": (lambda seed: Majority(), None),
    "tfidf": (lambda seed: TfidfModel(seed=seed), None),
    "tfidf_unweighted": (lambda seed: TfidfModel(balance="none", seed=seed), None),
    "tfidf_smote": (lambda seed: TfidfModel(balance="smote", seed=seed), None),
    "tfidf_romanised": (lambda seed: TfidfModel(seed=seed), with_romanised_copies),
    "amharic_bert": (lambda seed: TransformerModel(AMHARIC_BERT, seed=seed), None),
    "amharic_bert_romanised": (lambda seed: TransformerModel(AMHARIC_BERT, seed=seed),
                               with_romanised_copies),
}


def run_experiment(name: str) -> None:
    """Cross-validate one entry of EXPERIMENTS and save its predictions."""
    build, augment = EXPERIMENTS[name]
    parts = split_parts(load_reviews())
    core = parts["core"]
    extra = {part: parts[part]["text"].tolist() for part in ("romanised", "tigrinya", "neutral")}
    extra["counterfactual"] = counterfactual_sentences()["text"].tolist()
    start = time.time()
    print(f"{name}: {len(core)} reviews", flush=True)
    result = cross_validate(build, core["text"], core["target"], extra, augment,
                            log=lambda line: print(line, f"{time.time() - start:.0f}s", flush=True))
    folder = OUTPUTS / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{name}.npz", ids=core["id"].to_numpy(dtype="U6"),
                        seconds=time.time() - start, **result)
