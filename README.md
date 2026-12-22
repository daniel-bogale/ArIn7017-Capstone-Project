# Amharic sentiment analysis of Ethiopian app reviews: TF-IDF vs. BERT

ArIn7017 Natural Language Processing, Assignment 2 (Project 6), Addis Ababa Science and Technology University. Daniel Bogale, GSR0037/19.

The project predicts whether an Amharic app review is positive or negative. It compares TF-IDF with logistic regression against a fine-tuned Amharic BERT, then audits both for bias and privacy.

| What | Where |
|---|---|
| Report | [report/report.pdf](report/report.pdf) |
| Notebook, with outputs | [notebooks/amharic_app_review_sentiment.ipynb](notebooks/amharic_app_review_sentiment.ipynb) |
| Dataset | [data/processed/reviews.csv](data/processed/reviews.csv) |
| Slides | [slides/slides.pptx](slides/slides.pptx) |
| Live demo | [app.py](app.py) |

## Results

Five-fold cross-validation on 2,204 Amharic reviews in Ethiopic script (25% negative). The last column tests the same models on 170 Amharic reviews typed in Latin letters, which were never used in training.

| Model | Macro-F1 (95% CI) | F1 negative | AUC | Macro-F1, Latin script |
|---|---|---|---|---|
| Majority class | 0.428 | 0.000 | 0.500 | 0.433 |
| TF-IDF + LR | 0.788 (0.77 to 0.81) | 0.687 | 0.878 | 0.418 |
| Amharic BERT | 0.797 (0.78 to 0.82) | 0.703 | 0.877 | 0.457 |
| TF-IDF + LR, romanised copies | 0.784 (0.76 to 0.80) | 0.677 | 0.875 | 0.837 |
| Amharic BERT, romanised copies | 0.787 (0.77 to 0.81) | 0.691 | 0.876 | 0.790 |

- The two models tie (McNemar p = 0.50), and TF-IDF trains in a small fraction of the time.
- Both fail on Amharic typed in Latin letters. Adding romanised copies of the training reviews fixes most of it.
- BERT changes its answer when only an ethnic group name changes, in 2/6 test templates (TF-IDF: 0/6). Romanised copies do not fix this (3/6 and 1/6).

## Setup

You need Python 3.12.

```bash
git clone https://github.com/daniel-bogale/ArIn7017-Capstone-Project.git
cd ArIn7017-Capstone-Project
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter lab notebooks/amharic_app_review_sentiment.ipynb
```

Choose Run > Run All Cells. It takes about a minute, because it trains TF-IDF live and loads the saved BERT predictions from `outputs/predictions/`. Set `RETRAIN_BERT = True` in the first code cell to fine-tune BERT again. That downloads 160 MB and takes about 30 minutes on an Apple M4.

## Reproduce everything

```bash
python scripts/01_collect.py          # optional: collect the reviews again
python scripts/02_build_dataset.py    # optional: needs the raw file from step 1
python scripts/03_cross_validate.py   # all models, five folds
python scripts/05_export_results.py   # numbers and figures for the report
./report/build.sh                     # needs Tectonic
python -m pytest                      # tests
```

Steps 1 and 2 are optional because the cleaned dataset is in the repository. A new collection returns newer reviews, so its numbers will differ slightly. Seeds are fixed. BERT scores can still move in the third decimal on other hardware.

## Live demo

```bash
python scripts/04_train_final.py      # once, trains and saves both models
python app.py                         # opens on http://127.0.0.1:7860
```

## Data source

**Type: self-collected.** No public or synthetic dataset is used for training or for the reported scores.

| | |
|---|---|
| Source | Public Google Play reviews of 27 apps made in Ethiopia or for the Ethiopian market, listed in [apps.py](src/amsent/apps.py) |
| Method | [scripts/01_collect.py](scripts/01_collect.py), using [google-play-scraper](https://github.com/JoMingyu/google-play-scraper) 1.2.7 |
| Collected on | 22 December 2026 |
| Reviews written | April 2011 to December 2026 (raw), April 2014 to December 2026 (published) |
| Size | 63,266 raw reviews, 2,555 distinct reviews published, 2,204 used for training and testing |
| Labels | The reviewer's own stars: 1 and 2 negative, 3 neutral, 4 and 5 positive |
| Counts per app and star | [collection_log.csv](data/processed/collection_log.csv) |

### Columns in `reviews.csv`

| Column | Meaning |
|---|---|
| `id` | Row number, not a Google Play ID |
| `text` | Review text with personal data masked |
| `label`, `stars` | Label and the rating it comes from |
| `language` | `amharic` or `tigrinya`, set by a rule |
| `script` | `ethiopic`, `mixed` (Ethiopic with Latin words) or `romanised` (Amharic in Latin letters) |
| `app`, `sector` | App name and sector |
| `month` | Month the review was written |
| `copies` | How many reviewers wrote the same text |

### Consent and privacy

The reviews are public, but the writers did not give individual consent. Reviewer names, photos and review IDs were never saved. Phone numbers, e-mail addresses, links, handles, long numbers and person names in the text are masked ([anonymise.py](src/amsent/anonymise.py), [names.py](src/amsent/names.py)). The saved BERT predictions were made just before the last four names were masked, in four reviews. Masking can miss a name, and a public review can still be found by searching for its text. The unmasked raw file is not in this repository.

If you wrote one of these reviews and want it removed, open an issue with its `id`.

### Terms of use

The code is under the [MIT licence](LICENSE). That licence does not cover the review texts, which belong to their authors. Use them for coursework and research only, and do not try to identify the writers. Google Play's terms of service apply to any new collection.

### Pretrained models

| Model | Use |
|---|---|
| [rasyosef/bert-medium-amharic](https://huggingface.co/rasyosef/bert-medium-amharic) | Fine-tuned for sentiment |
| [rasyosef/bert-medium-amharic-finetuned-ner](https://huggingface.co/rasyosef/bert-medium-amharic-finetuned-ner) | Finds person names to mask |

## Layout

```
app.py                live demo
data/processed/       dataset, collection log, privacy scan
notebooks/            the documented notebook
outputs/              saved predictions, results and figures
report/, slides/      report and presentation
scripts/              the pipeline, in order
src/amsent/           the package that everything uses
tests/                unit tests
```
