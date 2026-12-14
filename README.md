
### AraBERT


**One Arabic tweet in, one of three labels out: Positive, Neutral or Negative. A TF-IDF and Logistic Regression baseline sets the floor, then five BERT-family models are trained and compared on the same split, with the final comparison planned on the shared test file.**

<img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white"> <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-backend-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"> <img alt="Transformers" src="https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"> <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-baseline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"> <img alt="Google Colab" src="https://img.shields.io/badge/Google_Colab-T4_GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white">

<img alt="tweets 18678" src="https://img.shields.io/badge/tweets-18%2C678-blue?style=flat-square"> <img alt="classes 3" src="https://img.shields.io/badge/classes-3-blue?style=flat-square"> <img alt="models 6" src="https://img.shields.io/badge/models-6-blue?style=flat-square"> <img alt="best validation macro F1 0.828" src="https://img.shields.io/badge/best_val_macro_F1-0.828-orange?style=flat-square"> <img alt="notebooks 7" src="https://img.shields.io/badge/notebooks-7-blue?style=flat-square"> <img alt="status in progress" src="https://img.shields.io/badge/status-in_progress-orange?style=flat-square">

**AI Skills course, Idea 8 (NLP), team of 6**

</div>

---

## 📋 Table of contents

- [What this project does](#-what-this-project-does)
- [The data](#-the-data)
- [The split](#-the-split)
- [Models and results](#-models-and-results)
- [Repository structure](#-repository-structure)
- [How to run](#-how-to-run)
- [The trained AraBERT model](#-the-trained-arabert-model)
- [Team and branches](#-team-and-branches)
- [Notes](#-notes)
- [Attribution](#-attribution)

---

## 🎯 What this project does

Sentiment classification on Arabic tweets. The model reads the text of a tweet and returns **one of three labels**: Positive, Neutral or Negative. It is a classification problem, not a regression one, so the numbers below are accuracy and F1, not an error in units.

Arabic makes this harder than the label set suggests. The same word can carry a different tone in Egyptian and Gulf Arabic, diacritics are usually left out, letters get repeated for emphasis, and Latin script and emoji sit inside the same sentence. A bag of words handles some of that and misses the rest, which is exactly why the comparison in this project matters: **how much does a model that was pretrained on Arabic actually buy us over a classic baseline, and which of the five does it best?**

| Question | Answer |
|---|---|
| What is predicted? | One label per tweet: Positive, Neutral or Negative |
| From what? | The tweet text, in Arabic, modern standard with dialect mixed in |
| How much data? | 18,678 tweets, 18,545 after removing duplicate texts |
| How is it tested? | One stratified 80/10/10 split shared by every member. Every model reports validation numbers; the final comparison is planned on the shared test file |
| Which models? | TF-IDF with Logistic Regression, AraBERT, MARBERT, CAMeLBERT, mBERT, XLM-R |
| How good is it so far? | Validation accuracy 0.842 and macro F1 0.828 for AraBERT, against 0.773 and 0.753 for the baseline |

Six members, one branch each, and one notebook per phase or per model. Nothing here depends on a member's own machine: the notebooks are written to run in Google Colab on the three CSV files in `data/`.

---

## 📦 The data

**ArSAS**, a corpus of Arabic tweets built for sentiment and speech-act classification. The team uses the Hugging Face copy of it, which carries the sentiment labels.

| | |
|---|---|
| Source | Hugging Face dataset [`Qanadil/ArSAS`](https://huggingface.co/datasets/Qanadil/ArSAS) |
| Paper | ArSAS: An Arabic Speech-Act and Sentiment Corpus of Tweets, Elmadany, Mubarak and Magdy, LREC 2018 |
| Rows | 18,678 tweets |
| Labels | 3: Positive, Neutral, Negative |
| Language | Arabic, modern standard with Egyptian and Gulf dialect mixed in |
| Rows after cleaning | 18,545 |

`01_data_and_baseline.ipynb` starts from the raw ArSAS file and produces everything after it. The cleaning steps, in the order the notebook runs them:

1. **No missing values.** The text and label columns were checked first, so nothing below is a workaround for nulls.
2. **Duplicate texts removed, then removed again.** The raw text had 88 repeated tweets, and after the text was normalized into the `clean` column another set of duplicates appeared: 28 validation texts and 13 test texts were still sitting in the training rows. Removing duplicates on the cleaned text before splitting is what closed that, so no tweet text appears in two splits. This is the step that matters most, because a duplicated tweet on both sides of the split makes a model look better than it is.
3. **A `clean` column, next to the original.** The model notebooks train on `clean`; the tweet as written stays in the same row for anyone reading the data or the error analysis.
4. **Long tweets kept.** 133 rows run past 300 characters. They are real tweets, so they stay in the data and are only left out of the length plot.

The three files the split produces, which every model notebook reads:

| File | Made by | Rows | What it is |
|---|---|---|---|
| `data/raw/` | downloaded | 18,678 | the ArSAS file exactly as it comes from Hugging Face |
| `data/train.csv` | `01_data_and_baseline.ipynb` | 14,872 | 80%, the rows every model trains on |
| `data/validation.csv` | `01_data_and_baseline.ipynb` | 1,831 | 10%, the rows every model is compared on |
| `data/test.csv` | `01_data_and_baseline.ipynb` | 1,842 | 10%, kept for the final comparison |

---

## 🔀 The split

One split, made once and saved as CSVs in `data/`, so all six members train and validate on exactly the same rows. It is stratified on the label, so the three classes keep their proportions in all three files, and it uses seed 42, so anyone who reruns the notebook gets the same files back.

**The test file is held for the final comparison.** The model notebooks report validation numbers. The final comparison is planned to read `data/test.csv` once, for all six models together, in `07_final_comparison.ipynb`. That is the point of holding it back: a test file that gets looked at six times stops being a test file, and the comparison at the end would then measure how often each member tuned against it.

---

## 🧪 Models and results

Every number in the table below comes from `data/validation.csv`, the 1,831 rows every model validates on. The final comparison is planned on the shared test file, so the two columns are validation scores and nothing here is a test result.

| Model | Checkpoint | Validation accuracy | Validation macro F1 | Notebook |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | scikit-learn, TF-IDF over the cleaned text | 0.773 | 0.753 | `01_data_and_baseline.ipynb` |
| AraBERT | `aubmindlab/bert-base-arabertv02` | **0.842** | **0.828** | `02_arabert.ipynb` |
| MARBERT | `UBC-NLP/MARBERT` | pending | pending | `03_marbert.ipynb` |
| CAMeLBERT Mix | `CAMeL-Lab/bert-base-arabic-camelbert-mix` | pending | pending | `04_camelbert.ipynb` |
| mBERT | `bert-base-multilingual-cased` | **0.7870** | **0.7715** | `05_mbert.ipynb` |
| XLM-R | `xlm-roberta-base` | pending | pending | `06_xlmr.ipynb` |

The four pending rows are the plan the team agreed on. Each member's notebook is the source of truth for the checkpoint it actually uses, and its row is filled in with the numbers when that notebook is merged.

### How AraBERT was trained

| Setting | Value |
|---|---|
| Base model | `aubmindlab/bert-base-arabertv02` |
| Max sequence length | 128 tokens |
| Epochs | 3 |
| Batch size | 32 |
| Learning rate | 2e-5 |
| Seed | 42 |
| Hardware | one T4 GPU on Colab |

### What the numbers say

- **AraBERT beats the baseline by 6.9 points of accuracy and 7.5 points of macro F1** on the same 1,831 validation rows. That is the gap between counting words and a model that arrived already knowing Arabic, and it is the number the rest of the comparison has to live up to.
- **Positive is the weak class.** It scores an F1 of 0.75 with a recall of 0.70, and 95 Positive tweets came back as Neutral, so when the model misses a Positive it lands on Neutral far more often than on Negative.
- **Negative is the strongest class.** It comes out of the same per class report with the highest F1 of the three, which is the class most of these models get right first.
- **Validation loss went up in the last epoch**, 0.4135 to 0.4459, while macro F1 still improved. Three epochs is where this run stopped. Early stopping on macro F1 is the first thing to add, because the third epoch is already costing a little overfitting to buy a little accuracy.

---

## 🗂 Repository structure

**Proposed layout.** The repository is being built branch by branch, so the tree below is the target rather than a listing of what is in it today. The folder and notebook names are the ones the team agreed on; a member's notebook decides the final name once it lands.

```text
README.md                          this file
requirements.txt                   the libraries the notebooks import (proposed)
data/
├── raw/                           the ArSAS file as downloaded from Hugging Face
├── train.csv                      14,872 rows
├── validation.csv                 1,831 rows
└── test.csv                       1,842 rows, kept for the final comparison
notebooks/
├── 01_data_and_baseline.ipynb     cleaning, the split, and the TF-IDF baseline
├── 02_arabert.ipynb               AraBERT
├── 03_marbert.ipynb               MARBERT
├── 04_camelbert.ipynb             CAMeLBERT Mix
├── 05_mbert.ipynb                 multilingual BERT
├── 06_xlmr.ipynb                  XLM-R
└── 07_final_comparison.ipynb      every model on the test file, side by side
models/
└── README.md                      where each trained model is and how to load it
docs/
└── figures/                       confusion matrices, per class F1, the comparison chart
```

The same list, with what each part is for:

| Path | What it is |
|---|---|
| `data/raw/` | the corpus exactly as published, never edited |
| `data/train.csv`, `data/validation.csv`, `data/test.csv` | the three files the split produces, saved in `data/` so every member trains on the same rows |
| `notebooks/01` | cleaning, duplicate removal, the split, and the baseline that everything else is measured against |
| `notebooks/02` to `06` | one BERT-family model each, all ending in the same two validation numbers |
| `notebooks/07` | the final comparison: every model on the shared test file |
| `models/` | the download link for each trained model, with its size and its label order |
| `docs/figures/` | the plots used in the report and in the final section of this file |

---

## 🚀 How to run

1. **Open the notebook in Colab.** In Colab, File, Open notebook, GitHub tab, paste the repository URL, then pick the notebook. Nothing needs installing on a member's own machine.
2. **Turn on the GPU for `02` to `06`.** Runtime, Change runtime type, T4 GPU. `01` runs on a CPU in well under a minute.
3. **Run `01` first.** It downloads ArSAS from Hugging Face, cleans it, and writes the three CSVs into `data/`. Every other notebook reads those three files, so a fresh Colab session needs either `01` or the three CSVs uploaded into `data/`.
4. **Then run your own model notebook from top to bottom.** It reads the CSVs, trains, prints the validation accuracy and macro F1, and saves the model to Google Drive rather than into the repository.
5. **Leave `07` until every model notebook is merged.** It is the final comparison, planned to run once on the shared test file.

The notebooks use the stack Colab already ships with: PyTorch, Hugging Face `transformers` and `datasets`, scikit-learn and pandas. If a notebook asks for a version that is missing, install it in that notebook.

---

## 💾 The trained AraBERT model

The fine-tuned model is **479.4 MB** zipped, which is over GitHub's 100 MB file limit, so the weights are not in the repository. They are on Google Drive:

**[arabert_model.zip](https://drive.google.com/file/d/1SYweDUTlo4_Gi9KotMNTpjoSv74FhiDB/view)**

Unzip it, then load it with the tokenizer that was saved beside it:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("arabert_model")
model = AutoModelForSequenceClassification.from_pretrained("arabert_model")
```

The label order is in the saved `config.json` under `id2label`. Read it from there instead of assuming an order, because a model that is loaded with the labels in the wrong order gives confident answers with the wrong names on them.

---

## 👥 Team and branches

Six members, one branch each. Every member commits from their own GitHub account on their own branch, and changes reach `main` through a pull request, so the commit history shows who did what.

| Member | Branch | Part |
|---|---|---|
| Nader Mostafa | `member/nader` | AraBERT (`02`), with the data and baseline notebook (`01`) |
| Youssef Ibrahim | `member/youssef-ibrahim` | to be agreed |
| Yousef Ehab | `member/yousef-ehab` | to be agreed |
| Naja Mahmoud | `member/naja-mahmoud` | mBERT (`05`) |
| Mohamed Abdallah | `member/mohamed-abdallah` | to be agreed |
| Hana Hamam | `member/hana-hamam` | to be agreed |

AraBERT is taken, so four BERT models are left to cover: MARBERT, CAMeLBERT, mBERT and XLM-R. Which member takes which is the team's call, and this table gets the model name in place of "to be agreed" as each notebook is merged.

---

## 📝 Notes

- **Keep the test file for the final comparison.** If a number needs checking before `07`, check it on validation. A test file used for tuning stops being a fair test.
- **Duplicates were removed twice on purpose.** Once on the raw text and once on the cleaned text. Skipping the second pass is how the same tweet ends up in training and validation, and it is a mistake that shows up as a suspiciously good score, not as an error.
- **Long tweets stay in.** 133 rows are longer than 300 characters. They are only excluded from the length plot.
- **Model weights do not go into git.** Anything over 100 MB stays on Drive, with the link and the label order recorded next to the model, in `models/`.
- **One notebook per phase, one model per notebook.** A member who adds a second model adds a second notebook, so the comparison in `07` keeps reading one file per model.
- **Report the validation numbers exactly as the notebook prints them.** The comparison at the end is only worth something if the six rows came from the same file.

---

## 📚 Attribution

- **Dataset:** ArSAS, An Arabic Speech-Act and Sentiment Corpus of Tweets. AbdelRahim A. Elmadany, Hamdy Mubarak, Walid Magdy. LREC 2018. Loaded from the Hugging Face copy at [`Qanadil/ArSAS`](https://huggingface.co/datasets/Qanadil/ArSAS).
- **AraBERT:** [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02), AUB MindLab.
- **Baseline:** scikit-learn, TF-IDF vectorizer with Logistic Regression.

## CAMeLBERT 3-Class Sentiment Analysis

- **Model:** `CAMeL-Lab/bert-base-arabic-camelbert-mix`
- **Task:** Arabic Sentiment Analysis
- **Classes:** Negative, Neutral, Positive
- **Maximum Sequence Length:** 128
- **Test Samples:** 1,842
- **Model Files:** Available on Google Drive.

[Download CAMeLBERT Model](https://drive.google.com/drive/folders/1_mOZLj2bllQ0vJp9F2MDzffHssOeIP0S?usp=sharing)

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 84.42% |
| Macro Precision | 83.63% |
| Macro Recall | 83.68% |
| Macro F1-score | 83.59% |
