# Arabic Sentiment Analysis on ArSAS

This project classifies Arabic tweets as **Negative**, **Neutral**, or **Positive**. It compares a word-level TF-IDF and logistic regression baseline with five fine-tuned transformer models. AraBERT achieved the highest test macro F1 (85.41%). The Streamlit application serves the lightweight baseline so users can classify a sentence locally without downloading a transformer checkpoint.

## Dataset

ArSAS is an annotated corpus of Arabic tweets with both sentiment and speech-act labels. This project predicts the `Sentiment_label` field. The data preparation notebook removes links, mentions, hashtag markers, diacritics, and tatweel, normalizes variants of alef, and produces the `clean` text column. [Dataset used by the notebook on Hugging Face](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets)

| Split | Negative | Neutral | Positive | Total |
|---|---:|---:|---:|---:|
| Training | 5,872 | 5,496 | 3,504 | 14,872 |
| Validation | 728 | 668 | 435 | 1,831 |
| Test | 726 | 680 | 436 | 1,842 |

The split files are in `data/`. Use training data to fit models, validation data to choose a checkpoint, and the held-out test set for final comparison. Positive tweets are the smallest class in every split. Macro F1 gives each sentiment equal weight.

## Run the application

Extract the application package and open a terminal in the folder containing `app.py`, `sentiment.py`, and `model.json`. On Windows, use the following PowerShell commands.

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install streamlit
.\.venv\Scripts\python -m streamlit run app.py
```

Open the local URL printed by Streamlit, enter an Arabic sentence, and select **Analyze sentiment**. The result shows the predicted class and its model probability. The app loads the vocabulary and trained weights from `model.json`. Scikit-learn is required for baseline training only.

## Run the notebooks

The [training repository](https://github.com/nader-mostafa/NLP-Arabic-Sentiment) contains the notebooks and prepared CSVs. For transformer training, open a notebook in Google Colab, select a GPU runtime, run its installation cell, and execute the cells in order. Internet access is needed for the initial dataset or checkpoint download. For local Jupyter, run these commands from the extracted project root after creating the environment above.

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install jupyterlab lime evaluate
.\.venv\Scripts\python -m jupyterlab
```

| Notebook in `notebooks/` | What to run and check |
|---|---|
| `01_data_and_baseline.ipynb` | Run first to reproduce preprocessing and train the baseline. Set the working directory to the project root before saving so `data/` points to the shared splits. |
| `02_arabert_fixed.ipynb` | Fine-tune AraBERT with its Arabic preprocessor. Set `DATA_DIR` to the folder containing the three CSVs. |
| `marbert.ipynb` | Run MARBERT's learning-rate trials and final evaluation using the same `DATA_DIR`. |
| `CAMeLBERT_Training_From_Scratch2 (2).ipynb` | Fine-tune the pretrained CAMeLBERT-Mix checkpoint. Set `data_path` to the CSV directory and replace the author's Colab and Drive paths with your own before training and reloading the checkpoint. |
| `mBERT(_).ipynb` | Run the multilingual BERT experiment. It loads the split CSVs from the repository URL and compares checkpoints by validation macro F1. |
| `xlmr_arsas.ipynb` | Fine-tune XLM-RoBERTa (`FacebookAI/xlm-roberta-base`) for 3 epochs with batch size 8, learning rate 2e-5 and maximum length 128, using the original `Tweet_text` column. In Colab, upload a ZIP of the three CSVs and match the filenames in the loading cell, which expects `train (1).csv` for training. |

The transformer notebooks can run independently using the supplied splits. In local Jupyter, skip Colab-only Drive mount and upload cells, and use local directories for data and model exports.

## Run a prediction API

The packaged interface is Streamlit. To serve the same baseline over HTTP, save the following optional adapter as `api.py` alongside `sentiment.py` and `model.json`. It applies the same input cleaning as the app.

```python
import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentiment import predict

app = FastAPI(title="Arabic Sentiment API")


class Review(BaseModel):
    text: str


@app.post("/predict")
def classify(review: Review):
    text = re.sub(r"http\S+|@\w+|#", " ", review.text)
    text = re.sub(r"[ًٌٍَُِّْـ]", "", text)
    text = re.sub("[إأآ]", "ا", text).strip()
    if not text:
        raise HTTPException(422, "Enter an Arabic sentence.")
    label, confidence = predict(text)
    return {"sentiment": label, "confidence": confidence}
```

```powershell
.\.venv\Scripts\python -m pip install fastapi uvicorn
.\.venv\Scripts\python -m uvicorn api:app
```

Open [the interactive API docs](http://127.0.0.1:8000/docs), expand **POST /predict**, choose **Try it out**, and submit the JSON below. The response contains the English sentiment label and its probability from 0 to 1.

```json
{"text": "أنا سعيد جدا وفرحان"}
```

## Model comparison

Table values are on a 0–1 scale; the graphs and text use percentages. Accuracy measures the share of correctly classified tweets. Macro F1 averages the three class-level F1 scores.

| Model | Validation Accuracy | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.7733 | 0.7529 | 0.7763 | 0.7608 |
| mBERT | 0.7870 | 0.7715 | 0.7910 | 0.7789 |
| XLM-RoBERTa | 0.8170 | 0.8037 | 0.8241 | 0.8129 |
| CAMeLBERT-Mix | 0.8269 | 0.8123 | 0.8442 | 0.8359 |
| MARBERT | 0.8362 | 0.8238 | 0.8545 | 0.8476 |
| **AraBERT** | **0.8438** | **0.8330** | **0.8599** | **0.8541** |

Baseline values were calculated with the packaged model on the supplied cleaned CSVs. The original baseline notebook reports validation macro F1 of 75.34%. Transformer results come from the saved evaluation outputs. CAMeLBERT's validation values were calculated from its validation confusion matrix.

### Performance graphs

Both graphs use the same model order and a 0–100% scale. The table above supplies exact values for Markdown viewers without Mermaid support.

```mermaid
xychart-beta
    title "Test accuracy"
    x-axis ["TF-IDF", "mBERT", "XLM-R", "CAMeLBERT", "MARBERT", "AraBERT"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [77.63, 79.10, 82.41, 84.42, 85.45, 85.99]
```

```mermaid
xychart-beta
    title "Test macro F1"
    x-axis ["TF-IDF", "mBERT", "XLM-R", "CAMeLBERT", "MARBERT", "AraBERT"]
    y-axis "Macro F1 (%)" 0 --> 100
    bar [76.08, 77.89, 81.29, 83.59, 84.76, 85.41]
```

AraBERT leads MARBERT by 0.65 percentage points in test macro F1. The largest improvement over the baseline comes from the Arabic transformer models, which each gain more than seven points on this metric. Among the multilingual models, XLM-RoBERTa gains 5.21 points and mBERT gains 1.81 points.

## Team contributions

| Team member | Contribution |
|---|---|
| Nader Mostafa | Prepared the shared data splits, trained the TF-IDF baseline, and fine-tuned and evaluated AraBERT. |
| Youssef Ibrahim | Fine-tuned MARBERT, compared learning rates, and evaluated the selected checkpoint. |
| Hana Hamam | Fine-tuned CAMeLBERT-Mix and produced validation and test reports and confusion matrices. |
| Naja Mahmoud | Fine-tuned mBERT, compared checkpoints, and documented its performance against the baseline. |
| Mohamed Abdallah | Fine-tuned XLM-RoBERTa, evaluated it on the validation and test sets, and measured model size and inference time. |

# Files Downloading

### AraBERT

* Model: aubmindlab/bert-base-arabertv02
* Classes: Negative, Neutral, Positive
* Model Size: 479.4 MB
* Download: [Google Drive](https://drive.google.com/file/d/1SYweDUTlo4_Gi9KotMNTpjoSv74FhiDB/view?usp=drive_link)

  
### CAMeLBERT

* Model: CAMeL-Lab/bert-base-arabic-camelbert-mix
* Classes: Negative, Neutral, Positive
* Model Size: 416.1 MB
- Download: [Google Drive](https://drive.google.com/drive/folders/1_mOZLj2bllQ0vJp9F2MDzffHssOeIP0S?usp=sharing)

### mBERT

* Model: bert-base-multilingual-cased
* Classes: Negative, Neutral, Positive
* Model Size: 681.3 MB
* Download: [Google Drive](https://drive.google.com/file/d/1Gc0giR-WwIovpXyYtH6G2UroYrsAtv_k/view?usp=sharing)

### MARBERT

* Model: UBC-NLP/MARBERT
* Classes: Negative, Neutral, Positive
* Model Size: 621.2 MB
* Download: [Google Drive](https://drive.google.com/drive/folders/1ZWQWNrOOh-Dip2T2nd3vZG_27jowV4l0)
