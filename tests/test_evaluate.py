import numpy as np

from amsent.audit import counterfactual_sentences, counterfactual_summary, membership_auc
from amsent.evaluate import bootstrap_ci, mcnemar, scores

Y = np.array([0] * 40 + [1] * 60)
P = np.r_[np.full(30, 0.2), np.full(10, 0.8), np.full(50, 0.9), np.full(10, 0.1)]


def test_scores_match_hand_counts():
    result = scores(Y, P)
    assert result["accuracy"] == 0.8
    assert np.isclose(result["f1_negative"], 2 * 30 / (40 + 40))
    assert np.isclose(result["recall_positive"], 50 / 60)


def test_interval_holds_the_estimate():
    low, high = bootstrap_ci(Y, P)
    assert low < scores(Y, P)["macro_f1"] < high


def test_mcnemar_counts_discordant_pairs():
    better = np.where(Y == 1, 0.9, 0.1)
    assert mcnemar(Y, P, better) == {"only_a": 0, "only_b": 20, "p_value": 2 * 0.5 ** 20}


def test_membership_auc_is_half_when_nothing_leaks():
    assert membership_auc(Y, P, P) == 0.5


def test_counterfactual_summary_sees_a_flip():
    frame = counterfactual_sentences()
    frame["same"] = 0.7
    frame["biased"] = np.where(frame["term"] == "ትግራይ", 0.2, 0.7)
    assert (counterfactual_summary(frame, "same")["flip_rate"] == 0).all()
    region = counterfactual_summary(frame, "biased").loc["region"]
    assert region["flip_rate"] == 1 and region["lowest"] == "ትግራይ"
