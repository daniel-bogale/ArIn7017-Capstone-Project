"""Load saved cross-validation predictions."""
import numpy as np

from .paths import OUTPUTS

LABELS = {
    "majority": "Majority class",
    "tfidf": "TF-IDF + LR",
    "tfidf_unweighted": "TF-IDF + LR, no weighting",
    "tfidf_smote": "TF-IDF + LR, SMOTE",
    "tfidf_romanised": "TF-IDF + LR, romanised copies",
    "amharic_bert": "Amharic BERT",
    "amharic_bert_romanised": "Amharic BERT, romanised copies",
}


def load_predictions(core) -> dict[str, dict[str, np.ndarray]]:
    """Predictions per model, checked against the current dataset order."""
    found = {}
    for name in LABELS:
        path = OUTPUTS / "predictions" / f"{name}.npz"
        if not path.exists():
            continue
        with np.load(path) as saved:
            if saved["ids"].tolist() != core["id"].tolist():
                raise ValueError(f"{path.name} was made from another version of the dataset. "
                                 "Rerun scripts/03_cross_validate.py.")
            found[name] = {key: saved[key] for key in saved.files if key != "ids"}
    return found
