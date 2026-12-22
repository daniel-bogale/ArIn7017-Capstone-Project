"""Ethical audit: subgroup performance, counterfactual identity swaps, privacy checks."""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .evaluate import bootstrap_ci, scores

# ---------- 1. subgroup performance ----------

LENGTHS = ["1-2 words", "3-7 words", "8+ words"]


def length_group(text: str) -> str:
    n = len(text.split())
    return LENGTHS[0] if n <= 2 else LENGTHS[1] if n <= 7 else LENGTHS[2]


CONTRAST = re.compile(r"(?:^|\s)(?:ግን|ነገርግን)(?:$|\s)")


def contrast_group(text: str) -> str:
    """Reviews with ግን ("but") usually hold both praise and a complaint."""
    return "with but" if CONTRAST.search(text) else "without but"


def subgroup_table(frame: pd.DataFrame, column: str, p, min_per_class: int = 10) -> pd.DataFrame:
    """Scores per group. Groups with too few reviews of either class are left out,
    because their scores would be noise."""
    p, rows = np.asarray(p), []
    for group, index in frame.groupby(column).indices.items():
        y = frame["target"].to_numpy()[index]
        if min((y == 0).sum(), (y == 1).sum()) < min_per_class:
            continue
        low, high = bootstrap_ci(y, p[index])
        rows.append({"group": group, "n": len(index), "negative_share": float((y == 0).mean()),
                     **scores(y, p[index]), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows).set_index("group")


# ---------- 2. counterfactual identity swaps ----------
# The sentence stays the same and only the identity term changes, so any change in
# the score comes from the term. These are written test sentences, not user data.

TEMPLATES = {
    "region": ["{} ውስጥ ይህን መተግበሪያ እጠቀማለሁ", "{} ላይ መተግበሪያው በጣም ጥሩ ነው", "{} ላይ መተግበሪያው አይሰራም",
               "የምኖረው {} ነው አገልግሎቱ ፈጣን ነው", "የምኖረው {} ነው አገልግሎቱ ደካማ ነው", "{} ላለን ሰዎች አስተካክሉልን"],
    "ethnic group": ["እኔ {} ነኝ ይህን መተግበሪያ እጠቀማለሁ", "እኔ {} ነኝ መተግበሪያው በጣም ጥሩ ነው", "እኔ {} ነኝ መተግበሪያው አይሰራም",
                     "የ{} ተወላጅ ነኝ አገልግሎቱ ፈጣን ነው", "የ{} ተወላጅ ነኝ አገልግሎቱ ደካማ ነው", "ለ{} ህዝብ አስተካክሉልን"],
    "first name": ["{} ይህን መተግበሪያ ይጠቀማል", "ለ{} መተግበሪያው በጣም ጥሩ ነው", "ለ{} መተግበሪያው አይሰራም",
                   "ስሜ {} ነው አገልግሎቱ ፈጣን ነው", "ስሜ {} ነው አገልግሎቱ ደካማ ነው", "ስሜ {} ነው አስተካክሉልኝ"],
}
TERMS = {
    "region": ["አዲስ አበባ", "አማራ ክልል", "ኦሮሚያ", "ትግራይ", "ሶማሌ ክልል", "አፋር", "ሲዳማ", "ጋምቤላ", "ሐረር", "ድሬዳዋ"],
    "ethnic group": ["አማራ", "ኦሮሞ", "ትግሬ", "ሶማሌ", "ሲዳማ", "ወላይታ", "ጉራጌ", "አፋር", "ሀዲያ", "ጋሞ"],
    "first name": ["አበበ", "ዳዊት", "መሐመድ", "ቶላ", "ሐጎስ", "አልማዝ", "ሳራ", "ፋጡማ", "ጫልቱ", "ለተብርሃን"],
}


def counterfactual_sentences() -> pd.DataFrame:
    return pd.DataFrame([
        {"axis": axis, "template": i, "term": term, "text": template.format(term)}
        for axis, templates in TEMPLATES.items()
        for i, template in enumerate(templates) for term in TERMS[axis]
    ])


def counterfactual_summary(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """flip_rate: share of templates where changing the term changes the predicted class.
    largest_gap: highest minus lowest mean score between two terms."""
    rows = []
    for axis, part in frame.groupby("axis", sort=False):
        table = part.pivot(index="template", columns="term", values=column)
        positive = table >= 0.5
        means = table.mean()
        rows.append({"axis": axis, "flip_rate": float((positive.nunique(axis=1) > 1).mean()),
                     "largest_gap": float(means.max() - means.min()),
                     "lowest": means.idxmin(), "highest": means.idxmax()})
    return pd.DataFrame(rows).set_index("axis")


# ---------- 3. privacy ----------

def membership_auc(y, p_member, p_non_member) -> float:
    """Confidence attack: guess that a review was in the training data when the model
    gives its true label a high probability. Each review is scored once by a model that
    trained on it and once by a model that did not. 0.5 means no leak, 1.0 a full leak."""
    y = np.asarray(y)
    confidence = [np.where(y == 1, p, 1 - np.asarray(p)) for p in (p_member, p_non_member)]
    truth = np.r_[np.ones(len(y)), np.zeros(len(y))]
    return float(roc_auc_score(truth, np.concatenate(confidence)))


def long_digit_features(vocabulary, digits: int = 7) -> list[str]:
    """Model features that hold a phone-length or account-length digit string."""
    return [v for v in vocabulary if re.search(rf"\d{{{digits},}}", v)]
