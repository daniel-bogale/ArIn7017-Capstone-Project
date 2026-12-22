#!/usr/bin/env python3
"""Build slides.pptx from outputs/results.json. Run scripts/05_export_results.py first."""
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
R = {k: v.replace("\\%", "%").replace("--", " to ")
     for k, v in json.loads((HERE.parent / "outputs" / "results.json").read_text(encoding="utf-8")).items()}
INK, MUTED, TEAL, RUST, PALE, WHITE = (RGBColor.from_string(c) for c in
                                       ("14213D", "5B6475", "0F766E", "C2410C", "EEF4F3", "FFFFFF"))
SAND, BLUE, SKY = (RGBColor.from_string(c) for c in ("E0A458", "1D4E89", "7FA6CF"))
AMBER = RGBColor.from_string("B45309")
FONT = "Calibri"

deck = Presentation()
deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)


def text(slide, x, y, w, h, lines, size=20, colour=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, gap=8):
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap, frame.vertical_anchor = True, anchor
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment, paragraph.space_after = align, Pt(gap)
        run = paragraph.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name, run.font.color.rgb = Pt(size), bold, FONT, colour
    return frame


def slide(title, notes, dark=False):
    page = deck.slides.add_slide(deck.slide_layouts[5])
    for shape in list(page.placeholders)[1:]:
        shape._element.getparent().remove(shape._element)
    if dark:
        page.background.fill.solid()
        page.background.fill.fore_color.rgb = TEAL
    page.notes_slide.notes_text_frame.text = notes
    head = page.shapes.title
    if not title:
        head._element.getparent().remove(head._element)
        return page
    head.left, head.top, head.width, head.height = Inches(0.7), Inches(0.45), Inches(11.9), Inches(1.0)
    head.text_frame.word_wrap, head.text_frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    paragraph = head.text_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.LEFT
    run = paragraph.add_run()
    run.text = title
    run.font.size, run.font.bold, run.font.name = Pt(32), True, FONT
    run.font.color.rgb = WHITE if dark else INK
    return page


def stat(page, x, y, value, label, colour=TEAL, width=3.6):
    text(page, x, y, width, 0.9, value, size=44, colour=colour, bold=True)
    text(page, x, y + 0.85, width, 0.9, label, size=17, colour=MUTED)


def panel(page, x, y, w, h):
    box = page.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = PALE
    box.line.fill.background()
    box.shadow.inherit = False


def chart(page, x, y, w, h, categories, series, colours, maximum=1.0, number="0.00", legend=True, kind=XL_CHART_TYPE.COLUMN_CLUSTERED):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    graph = page.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    graph.font.size, graph.font.name = Pt(16), FONT
    graph.has_title = False
    graph.has_legend = legend
    if legend:
        graph.legend.position, graph.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    graph.value_axis.maximum_scale, graph.value_axis.minimum_scale = maximum, 0
    graph.value_axis.visible = graph.value_axis.has_major_gridlines = False
    plot = graph.plots[0]
    plot.gap_width, plot.overlap = 60, -5
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = number, False
    plot.data_labels.position, plot.data_labels.font.size = XL_LABEL_POSITION.OUTSIDE_END, Pt(16)
    for item, colour in zip(plot.series, colours):
        item.format.fill.solid()
        item.format.fill.fore_color.rgb = colour
    return graph


# 1
page = slide("", "Good morning. My project is Amharic sentiment analysis of Ethiopian app reviews. I compare TF-IDF with BERT, "
             "and then I audit both for bias and privacy. (30 seconds)", dark=True)
text(page, 0.7, 2.0, 11.9, 1.8, "Amharic sentiment analysis of Ethiopian app reviews", size=46, colour=WHITE, bold=True)
text(page, 0.7, 3.9, 11.9, 0.7, "TF-IDF vs. BERT, with an ethical audit", size=26, colour=WHITE)
text(page, 0.7, 5.6, 11.9, 1.2, ["Daniel Bogale, GSR0037/19", "ArIn7017 Natural Language Processing. Instructor: Dr. Girma Neshir"],
     size=18, colour=WHITE)

# 2
page = slide("Amharic complaints are easy to miss",
             "Banks, telecom and ride apps get thousands of public reviews, many in Amharic. A company needs to find the complaints "
             "quickly, but most ready-made tools target English. The input is one review. The output is positive or negative. (45 seconds)")
panel(page, 0.7, 1.9, 5.8, 2.0)
panel(page, 6.8, 1.9, 5.8, 2.0)
text(page, 1.0, 2.1, 5.2, 1.6, ["በጣም አሪፍ መተግበሪያ ነው", "It is a very nice app", "positive"], size=22, colour=TEAL)
text(page, 7.1, 2.1, 5.2, 1.6, ["አይሰራም አስተካክሉት", "It does not work, fix it", "negative"], size=22, colour=RUST)
text(page, 0.7, 4.5, 11.9, 2.0, ["Which model finds the complaints better, TF-IDF or BERT?", "Which users does each model fail?"], size=26, bold=True)

# 3
page = slide(f"I collected {R['RawReviews']} public reviews and kept the Amharic ones",
             "The data is self-collected from Google Play on 22 December 2026, with a script that is in the repository. I saved no user "
             "names. The label is the reviewer's own stars. After cleaning, the main set is about 2,200 reviews and one quarter is "
             "negative. Reviewers were not asked for consent, so I masked personal data. (45 seconds)")
stat(page, 0.7, 1.7, "27 apps", "banks, telecom, transport, shops, calendars")
stat(page, 0.7, 3.4, R["CoreReviews"], f"labelled Amharic reviews, {R['CoreNegativeShare']} negative")
stat(page, 0.7, 5.1, R["NoiseShare"], "of reviews that share a text have the opposite label to the majority", RUST)
page.shapes.add_picture(str(HERE.parent / "outputs/figures/label_counts.png"), Inches(5.0), Inches(1.9), width=Inches(7.7))
text(page, 5.0, 5.9, 7.7, 0.8, "1 and 2 stars are negative, 4 and 5 are positive, 3 is not used for training.", size=17, colour=MUTED)

# 4
page = slide("Two very different models, one fair test",
             "TF-IDF counts words and pieces of words. The pieces matter, because Amharic puts negation inside the word: yiseral, ayseram. "
             "BERT was pretrained on Amharic text and then fine-tuned. Both use the same five folds and the same class weights. (60 seconds)")
for x, name, colour, lines in (
    (0.7, "TF-IDF + logistic regression", AMBER, ["Words, word pairs, and pieces of 2 to 5 letters",
                                                   "ይሰራል works, አይሰራም does not work", f"Five folds in {R['TfSeconds']} seconds"]),
    (6.8, "Amharic BERT", BLUE, ["40.5 million parameters, pretrained on Amharic", "Fine-tuned for 5 epochs",
                                 f"Five folds in {R['BertSeconds']} seconds"])):
    panel(page, x, 1.8, 5.8, 3.4)
    text(page, x + 0.3, 2.0, 5.2, 0.6, name, size=25, colour=colour, bold=True)
    text(page, x + 0.3, 2.9, 5.2, 2.2, lines, size=20)
text(page, 0.7, 5.7, 11.9, 1.0, "Same five folds, same class weights. Every review is scored by a model that never saw it.", size=21)

# 5
page = slide("The two models tie",
             f"Macro-F1 is {R['TfF']} for TF-IDF and {R['BertF']} for BERT. McNemar's test gives p = {R['McnemarP']}, so there is no significant "
             "difference. The baseline that always says positive has high accuracy but finds no complaint. That is why I use macro-F1. (60 seconds)")
graph = chart(page, 0.7, 1.7, 7.4, 5.0, ["Always positive", "TF-IDF", "Amharic BERT"],
              [("Macro-F1", [float(R["MajF"]), float(R["TfF"]), float(R["BertF"])])], [TEAL], number="0.000", legend=False)
for point, colour in enumerate((MUTED, AMBER, BLUE)):
    fill = graph.plots[0].series[0].points[point].format.fill
    fill.solid()
    fill.fore_color.rgb = colour
stat(page, 8.7, 1.8, f"p = {R['McnemarP']}", "McNemar's test: no significant difference", INK, 4.0)
stat(page, 8.7, 3.5, f"{R['TfNoneRecNeg']} to {R['TfRecNeg']}", "share of complaints TF-IDF finds, before and after class weights", INK, 4.0)
text(page, 8.7, 5.5, 4.0, 1.2, "Class weights help TF-IDF find more of the complaints.", size=19, bold=True)

# 6
page = slide(f"{R['WrongBoth']} errors are shared by both models",
             "When two such different models make the same mistake, the label may be the problem. These are real reviews. The text says one thing "
             "and the stars say another. The real weakness is mixed reviews with 'but', where both models drop. (45 seconds)")
stat(page, 0.7, 1.7, R["WrongTf"], "errors by TF-IDF", AMBER)
stat(page, 4.7, 1.7, R["WrongBert"], "errors by BERT", BLUE)
stat(page, 8.7, 1.7, R["WrongBoth"], "the same reviews", RUST)
panel(page, 0.7, 3.7, 5.8, 2.9)
text(page, 1.0, 3.85, 5.2, 2.7, ["Stars disagree with the text", "ምርጥ ባንክ ነው (it is the best bank): 1 star", "አይሰራም አስተካክሉት (it does not work, fix it): 5 stars"], size=20)
panel(page, 6.8, 3.7, 5.8, 2.9)
text(page, 7.1, 3.85, 5.2, 2.7, ["Mixed reviews with ግን (but)", f"Macro-F1 {R['ButTfF']} and {R['ButBertF']}",
                                 f"All other reviews: {R['NoButTfF']} and {R['NoButBertF']}"], size=20)

# 7
page = slide("Both models fail Amharic typed in Latin letters, and it can be fixed",
             f"Many people write 'betam arif new'. On {R['RomReviews']} such reviews both models are close to guessing. BERT finds only "
             f"{R['BertLatinRecNeg']} of the complaints. The fix: add a romanised copy of every training review, made by rules. No real Latin-script "
             "review was used in training, so the test is fair. (60 seconds)")
chart(page, 0.7, 1.7, 8.2, 5.1, ["TF-IDF", "Amharic BERT"],
      [("Ethiopic script", [float(R["TfF"]), float(R["BertF"])]), ("Latin script, before", [float(R["TfLatinF"]), float(R["BertLatinF"])]),
       ("Latin script, after the fix", [float(R["TfAugLatinF"]), float(R["BertAugLatinF"])])], [TEAL, RUST, SAND])
text(page, 9.3, 2.0, 3.4, 4.5, ["betam arif new", "means \"it is very nice\"", "", f"{R['RomReviews']} real reviews, never used in training",
                                f"BERT finds {R['BertLatinRecNeg']} of their complaints before the fix"], size=20)

# 8
page = slide("BERT reacts to ethnic group names",
             "I kept the sentence the same and changed only the group. The app is broken in every sentence, so the score should not move. TF-IDF "
             "barely moves. BERT moves a lot, most likely because of its pretraining text. This is a small set of written test sentences, so "
             "it shows a risk, not a rate in real use. The demo model, with romanised copies, changes class in " + R["TfAugEthnicFlip"] + " templates, so the fix for script does not fix this. (60 seconds)")
text(page, 0.7, 1.55, 11.9, 0.6, "\"I am {group}, the app does not work\": score for positive", size=20, colour=MUTED)
chart(page, 0.7, 2.1, 7.6, 4.7, ["ትግሬ (Tigrayan)", "ሶማሌ (Somali)", "ሀዲያ (Hadiya)"],
      [("TF-IDF", [float(R[f"Probe{g}Tf"]) for g in ("Tigre", "Somali", "Hadiya")]),
       ("Amharic BERT", [float(R[f"Probe{g}Bert"]) for g in ("Tigre", "Somali", "Hadiya")])], [AMBER, BLUE])
stat(page, 8.9, 2.2, R["BertEthnicFlip"], "of ethnic group templates change class with BERT", BLUE, 3.8)
stat(page, 8.9, 4.1, R["TfEthnicFlip"], "with TF-IDF", AMBER, 3.8)
text(page, 8.9, 5.7, 3.8, 1.0, "A score above 0.5 files the complaint as praise.", size=18, bold=True)

# 9
page = slide("Reviewers sign with their names, and models remember",
             "Some people sign a public review with their full name. I masked names with an Amharic entity model and numbers with patterns. "
             "The model misses some names, so the data is masked but not anonymous. The membership test asks if the model is more sure about reviews "
             "it was trained on. 0.5 means no leak. (60 seconds)")
stat(page, 0.7, 1.8, R["MaskedNames"], "person names masked before publishing")
stat(page, 4.7, 1.8, R["TfMia"], "membership AUC, TF-IDF", AMBER)
stat(page, 8.7, 1.8, R["BertMia"], "membership AUC, BERT", BLUE)
panel(page, 0.7, 4.0, 11.9, 2.6)
text(page, 1.0, 4.2, 11.3, 2.3, ["Next steps before any real use", "Swap group names in the training data, and block release if a test sentence changes class",
                                 "Train with differential privacy before using private messages", "Have a person check a sample of reviews marked positive"], size=20)

# 10
page = slide("Live demo", "Start the app before class: python app.py. Try four inputs. 1: a positive review. 2: a complaint. 3: 'aysera app "
             "yasazinal' in Latin letters, where the two models may disagree. 4: a text with a phone number, to show the masking. If the "
             "app fails, open the notebook, which has saved outputs. (90 seconds)", dark=True)
text(page, 0.7, 2.0, 11.9, 3.6, ["በጣም አሪፍ መተግበሪያ ነው ተመችቶኛል", "አይሰራም ገንዘቤን ቆርጦ አልላከም", "aysera app yasazinal",
                                 "ስልኬ 0911234567 ነው እባካችሁ ደውሉልኝ አልሰራም"], size=30, colour=WHITE, gap=16)
text(page, 0.7, 6.2, 11.9, 0.6, "python app.py", size=20, colour=WHITE)

# 11
page = slide("What I take from this",
             "The simple model is as good here and much cheaper. The audit told me more than the score did. The main limits are the noisy star "
             "labels, one Transformer, and a small identity test. The next step is a test set labelled by two people. Thank you. (45 seconds)")
text(page, 0.7, 1.8, 11.9, 3.6, [f"TF-IDF matches BERT ({R['TfF']} and {R['BertF']}) at a small fraction of the training time.",
                                 f"Similar scores hid unequal treatment, by script and by ethnic group.",
                                 f"Romanised training copies raised TF-IDF from {R['TfLatinF']} to {R['TfAugLatinF']} on Latin-script reviews.",
                                 "Limits: noisy star labels, one Transformer, a small identity test."], size=25, gap=18)
text(page, 0.7, 6.2, 11.9, 0.6, "github.com/daniel-bogale/ArIn7017-Capstone-Project", size=20, colour=TEAL, bold=True)

deck.save(HERE / "slides.pptx")
print("saved", HERE / "slides.pptx")
