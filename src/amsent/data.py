"""Load the dataset and split it into the parts the experiments use."""
import pandas as pd

from .paths import PROCESSED


def load_reviews() -> pd.DataFrame:
    frame = pd.read_csv(PROCESSED / "reviews.csv", keep_default_na=False)
    frame["target"] = frame["label"].map({"negative": 0, "positive": 1})  # neutral stays empty
    return frame


def split_parts(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """core: labelled Amharic in Ethiopic script, used for training and cross-validation.
    The other parts are never trained on. They test the model outside its training group."""
    labelled = frame[frame["target"].notna()].astype({"target": int})
    ethiopic = labelled["script"] != "romanised"
    amharic = labelled["language"] == "amharic"
    return {
        "core": labelled[ethiopic & amharic].reset_index(drop=True),
        "romanised": labelled[~ethiopic].reset_index(drop=True),
        "tigrinya": labelled[ethiopic & ~amharic].reset_index(drop=True),
        "neutral": frame[(frame["label"] == "neutral") & (frame["script"] != "romanised")
                         & (frame["language"] == "amharic")].reset_index(drop=True),
    }
