"""The two model families. Both take raw text and share one interface:
fit(texts, labels) and predict_proba(texts) -> P(positive)."""
from dataclasses import dataclass, field

import numpy as np

from .preprocess import normalise

SEED = 42


def best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Majority:
    """Baseline that always predicts the more frequent training class."""

    def fit(self, texts, labels):
        self.share = float(np.mean(labels))
        return self

    def predict_proba(self, texts):
        return np.full(len(texts), self.share)


@dataclass
class TfidfModel:
    """Word and character n-gram TF-IDF with logistic regression.

    Character n-grams catch shared stems, because Amharic marks person, tense
    and negation inside the word (ይሰራል works, አይሰራም does not work).
    balance: "weights", "smote" or "none".
    """
    balance: str = "weights"
    seed: int = SEED

    def fit(self, texts, labels):
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        from sklearn.pipeline import FeatureUnion

        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ])
        steps = [("features", features)]
        if self.balance == "smote":
            steps.append(("smote", SMOTE(random_state=self.seed)))
        weight = "balanced" if self.balance == "weights" else None
        steps.append(("classifier", LogisticRegression(class_weight=weight, max_iter=3000)))
        search = GridSearchCV(
            Pipeline(steps), {"classifier__alpha": [0.1, 0.3, 1, 3]}, scoring="f1_macro", n_jobs=-1,
            cv=StratifiedKFold(5, shuffle=True, random_state=self.seed))
        search.fit([normalise(t) for t in texts], labels)
        self.pipeline = search.best_estimator_
        self.best_alpha = search.best_params_["classifier__alpha"]
        return self

    def predict_proba(self, texts):
        return self.pipeline.predict_proba([normalise(t) for t in texts])[:, 1]


@dataclass
class TransformerModel:
    """Fine-tuned BERT-style encoder. Settings are fixed before
    cross-validation starts, so no test fold is used to choose them."""
    checkpoint: str
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 5e-5
    max_length: int = 96
    warmup_share: float = 0.1
    seed: int = SEED
    history: list = field(default_factory=list)

    def _batches(self, texts, labels=None, order=None, size=None):
        import torch
        order = np.arange(len(texts)) if order is None else order
        size = size or self.batch_size
        for start in range(0, len(order), size):
            index = order[start:start + size]
            batch = self.tokenizer([texts[i] for i in index], padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt").to(self.device)
            target = None if labels is None else torch.tensor([labels[i] for i in index], device=self.device)
            yield batch, target

    def fit(self, texts, labels):
        import torch
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  get_linear_schedule_with_warmup, set_seed)
        set_seed(self.seed)
        self.device = best_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint, num_labels=2, dtype=torch.float32).to(self.device)

        texts, labels = [normalise(t) for t in texts], np.asarray(labels)
        counts = np.bincount(labels, minlength=2)
        weights = torch.tensor(len(labels) / (2 * counts), dtype=torch.float32, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        optimiser = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        steps = self.epochs * int(np.ceil(len(texts) / self.batch_size))
        schedule = get_linear_schedule_with_warmup(optimiser, int(self.warmup_share * steps), steps)
        shuffler = np.random.default_rng(self.seed)

        self.model.train()
        self.history = []
        for _ in range(self.epochs):
            losses = []
            for batch, target in self._batches(texts, labels, shuffler.permutation(len(texts))):
                loss = loss_fn(self.model(**batch).logits, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad()
                losses.append(loss.item())
            self.history.append(float(np.mean(losses)))
        self.model.eval()
        return self

    def predict_proba(self, texts):
        import torch
        texts, out = [normalise(t) for t in texts], []
        with torch.no_grad():
            for batch, _ in self._batches(texts, size=64):
                out.append(torch.softmax(self.model(**batch).logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def save(self, folder):
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)

    @classmethod
    def load(cls, folder):
        """Load a model that `save` wrote, ready to predict."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        loaded = cls(checkpoint=str(folder))
        loaded.device = best_device()
        loaded.tokenizer = AutoTokenizer.from_pretrained(folder)
        loaded.model = AutoModelForSequenceClassification.from_pretrained(
            folder, dtype=torch.float32).to(loaded.device).eval()
        return loaded
