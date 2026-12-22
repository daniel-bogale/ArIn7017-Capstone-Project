#!/usr/bin/env python3
"""Export every number the report quotes, so text and results cannot drift apart.

Output: report/numbers.tex (LaTeX macros), outputs/results.json, figures
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from amsent import audit, evaluate, plots
from amsent.data import load_reviews, split_parts
from amsent.paths import OUTPUTS, PROCESSED, ROOT
from amsent.results import LABELS, load_predictions

SHORT = {"majority": "Maj", "tfidf": "Tf", "tfidf_unweighted": "TfNone", "tfidf_smote": "TfSmote",
         "tfidf_romanised": "TfAug", "amharic_bert": "Bert", "amharic_bert_romanised": "BertAug"}


class UniqueNames(dict):
    """A dict that refuses to store two different values under one name."""

    def add(self, items: dict[str, str]) -> None:
        for key, value in items.items():
            if self.get(key, value) != value:
                raise ValueError(f"{key} is used for both {self[key]} and {value}")
            self[key] = value


def main() -> None:
    parts = split_parts(load_reviews())
    core, romanised = parts["core"], parts["romanised"]
    y, y_rom = core["target"].to_numpy(), romanised["target"].to_numpy()
    results = load_predictions(core)
    stats = json.loads((PROCESSED / "dataset_stats.json").read_text())
    scan = pd.read_csv(PROCESSED / "privacy_scan.csv", index_col="type")["masked"]
    macros = UniqueNames()

    def two(value) -> str:
        return f"{value:.2f}"

    def three(value) -> str:
        return f"{value:.3f}"

    macros.add({
        "RawReviews": f"{stats['raw_reviews']:,}", "KeptReviews": f"{stats['kept_reviews']:,}",
        "PublishedReviews": f"{stats['published_reviews']:,}", "CoreReviews": f"{len(core):,}",
        "CoreNegative": f"{(y == 0).sum():,}", "CorePositive": f"{(y == 1).sum():,}",
        "CoreNegativeShare": f"{(y == 0).mean():.0%}".replace("%", r"\%"),
        "RomReviews": str(len(romanised)), "RomNegative": str((y_rom == 0).sum()),
        "NeutralReviews": str(len(parts["neutral"])), "TigrinyaReviews": str(len(parts["tigrinya"])),
        "NoiseTexts": str(stats["label_noise"]["repeated_texts"]),
        "NoiseReviews": str(stats["label_noise"]["reviews"]),
        "NoiseShare": f"{stats['label_noise']['minority_share']:.1%}".replace("%", r"\%"),
        "MissedNames": str(int(scan.get("NAME (second check)", 0))),
        "MaskedNames": str(int(scan.filter(like="NAME").sum())), "MaskedHandles": str(int(scan.get("HANDLE", 0))),
    })
    for name, saved in results.items():
        key, own, rom = SHORT[name], evaluate.scores(y, saved["out_of_fold"]), evaluate.scores(y_rom, saved["romanised"])
        low, high = evaluate.bootstrap_ci(y, saved["out_of_fold"])
        rom_low, rom_high = evaluate.bootstrap_ci(y_rom, saved["romanised"])
        macros.add({
            f"{key}F": three(own["macro_f1"]), f"{key}CI": f"{low:.2f}--{high:.2f}",
            f"{key}Neg": three(own["f1_negative"]), f"{key}Pos": three(own["f1_positive"]),
            f"{key}Acc": three(own["accuracy"]), f"{key}Auc": three(own["auc"]),
            f"{key}RecNeg": two(own["recall_negative"]), f"{key}RecPos": two(own["recall_positive"]),
            f"{key}LatinF": three(rom["macro_f1"]), f"{key}LatinCI": f"{rom_low:.2f}--{rom_high:.2f}",
            f"{key}LatinRecNeg": f"{rom['recall_negative']:.0%}".replace("%", r"\%"),
            f"{key}Mia": two(audit.membership_auc(y, saved["in_training"], saved["out_of_fold"])),
            f"{key}TrainF": two(evaluate.scores(y, saved["in_training"])["macro_f1"]),
            f"{key}Seconds": f"{float(saved['seconds']):.0f}",
        })

    tfidf, bert = results["tfidf"]["out_of_fold"], results["amharic_bert"]["out_of_fold"]
    wrong_t, wrong_b = (tfidf >= 0.5) != y, (bert >= 0.5) != y
    test = evaluate.mcnemar(y, tfidf, bert)
    macros.add({"McnemarP": two(test["p_value"]), "OnlyTf": str(test["only_a"]), "OnlyBert": str(test["only_b"]),
               "WrongTf": str(wrong_t.sum()), "WrongBert": str(wrong_b.sum()),
               "WrongBoth": str((wrong_t & wrong_b).sum())})

    swaps = audit.counterfactual_sentences()
    for name in ("tfidf", "tfidf_romanised", "amharic_bert", "amharic_bert_romanised"):
        swaps[name] = results[name]["counterfactual"]
        for axis, row in audit.counterfactual_summary(swaps, name).iterrows():
            axis_key = {"region": "Region", "ethnic group": "Ethnic", "first name": "Name"}[axis]
            macros[f"{SHORT[name]}{axis_key}Flip"] = f"{round(row['flip_rate'] * 6)}/6"  # six templates per axis
            macros[f"{SHORT[name]}{axis_key}Gap"] = two(row["largest_gap"])
    probe = swaps[(swaps["axis"] == "ethnic group") & (swaps["template"] == 2)].set_index("term")
    for term, key in {"ትግሬ": "Tigre", "ሀዲያ": "Hadiya", "ሶማሌ": "Somali"}.items():
        macros[f"Probe{key}Bert"] = two(probe.loc[term, "amharic_bert"])
        macros[f"Probe{key}Tf"] = two(probe.loc[term, "tfidf"])
    macros["ProbeLowTf"], macros["ProbeHighTf"] = two(probe["tfidf"].min()), two(probe["tfidf"].max())
    macros["ProbeLowBertTerm"], macros["ProbeHighBertTerm"] = (
        probe["amharic_bert"].idxmin(), probe["amharic_bert"].idxmax())

    core["length"] = core["text"].map(audit.length_group)
    core["contrast"] = core["text"].map(audit.contrast_group)
    groups = {"1-2 words": "Short", "3-7 words": "Middle", "8+ words": "Long", "ethiopic": "Pure", "mixed": "Mixed",
              "finance": "Finance", "media and tools": "Media", "telecom": "Telecom", "transport": "Transport", "with but": "But", "without but": "NoBut"}
    for column in ("length", "script", "sector", "contrast"):
        for name in ("tfidf", "amharic_bert"):
            table = audit.subgroup_table(core, column, results[name]["out_of_fold"])
            for group, row in table.iterrows():
                if group in groups:
                    key = f"{groups[group]}{SHORT[name]}"
                    macros.add({f"{key}F": two(row["macro_f1"]), f"{key}RecNeg": two(row["recall_negative"]),
                               f"{groups[group]}N": f"{int(row['n']):,}",
                               f"{groups[group]}Share": f"{row['negative_share']:.0%}".replace("%", r"\%")})

    lines = [rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items()]
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "numbers.tex").write_text(
        "% Written by scripts/05_export_results.py. Do not edit.\n" + "\n".join(lines) + "\n", encoding="utf-8")
    (OUTPUTS / "results.json").write_text(json.dumps(macros, ensure_ascii=False, indent=1), encoding="utf-8")

    names = [n for n in ("tfidf", "tfidf_romanised", "amharic_bert", "amharic_bert_romanised") if n in results]
    truth = {"Ethiopic script": (y, "out_of_fold"), "Latin script": (y_rom, "romanised")}
    value = pd.DataFrame({LABELS[n]: {row: evaluate.scores(t, results[n][k])["macro_f1"]
                                      for row, (t, k) in truth.items()} for n in names})
    bounds = [pd.DataFrame({LABELS[n]: {row: evaluate.bootstrap_ci(t, results[n][k])[side]
                                        for row, (t, k) in truth.items()} for n in names}) for side in (0, 1)]
    plots.grouped_bars(value, *bounds, name="script_gap", size=(4.4, 2.9))
    plots.label_counts(core)
    print(f"{len(macros)} numbers exported")


if __name__ == "__main__":
    main()
