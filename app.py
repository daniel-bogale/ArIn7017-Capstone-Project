#!/usr/bin/env python3
"""Live demo: type a review and compare the two sentiment models.

Run `python scripts/04_train_final.py` once, then `python app.py`.
Nothing the visitor types is saved.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import gradio as gr
import joblib

from amsent.anonymise import anonymise
from amsent.models import TransformerModel
from amsent.paths import MODELS
from amsent.script import is_ethiopic, is_tigrinya

EXAMPLES = [
    "በጣም አሪፍ መተግበሪያ ነው ተመችቶኛል",
    "አይሰራም ገንዘቤን ቆርጦ አልላከም",
    "ጥሩ ነበር ግን ከአፕዴት በኋላ አይከፍትም",
    "betam arif app new",
    "aysera app yasazinal",
    "ስልኬ 0911234567 ነው እባካችሁ ደውሉልኝ አልሰራም",
]


def load_models():
    if not (MODELS / "tfidf.joblib").exists() or not (MODELS / "amharic_bert").exists():
        sys.exit("Models not found. Run: python scripts/04_train_final.py")
    return joblib.load(MODELS / "tfidf.joblib"), TransformerModel.load(MODELS / "amharic_bert")


def note_for(text: str) -> str:
    if not is_ethiopic(text):
        return "This text is not in Ethiopic script. The audit found that Amharic BERT is unreliable here."
    if is_tigrinya(text):
        return "This looks like Tigrinya. Neither model was trained on it."
    return "Amharic in Ethiopic script, the kind of text the models were trained on."


def main() -> None:
    tfidf, bert = load_models()

    def predict(text: str):
        if not text.strip():
            raise gr.Error("Type a review first.")
        masked, _ = anonymise(text)
        results = []
        for model in (tfidf, bert):
            p = float(model.predict_proba([masked])[0])
            results.append({"positive": p, "negative": 1 - p})
        return masked, *results, note_for(masked)

    with gr.Blocks(title="Amharic app review sentiment") as demo:
        gr.Markdown("# Amharic app review sentiment\nTF-IDF with logistic regression against a fine-tuned Amharic BERT.")
        text = gr.Textbox(label="Review", lines=3)
        button = gr.Button("Predict", variant="primary")
        masked = gr.Textbox(label="Text the models see, after masking personal data")
        with gr.Row():
            left = gr.Label(label="TF-IDF + logistic regression")
            right = gr.Label(label="Amharic BERT")
        note = gr.Textbox(label="Scope note")
        gr.Examples(EXAMPLES, inputs=text)
        outputs = [masked, left, right, note]
        button.click(predict, text, outputs)
        text.submit(predict, text, outputs)
    demo.launch()


if __name__ == "__main__":
    main()
