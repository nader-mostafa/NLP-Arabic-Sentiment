
### AraBERT

- Model: aubmindlab/bert-base-arabertv02
- Classes: Negative, Neutral, Positive
- Model Size: 479.4 MB
- Download: [Google Drive](https://drive.google.com/file/d/1SYweDUTlo4_Gi9KotMNTpjoSv74FhiDB/view?usp=drive_link)

- 
### CAMeLBERT
 3-Class Sentiment Analysis
Model: CAMeL-Lab/bert-base-arabic-camelbert-mix
Task: Arabic Sentiment Analysis
Classes: Negative, Neutral, Positive
Maximum Sequence Length: 128
Test Samples: 1,842
Model Files: Available on Google Drive.

- Download: [Google Drive](https://drive.google.com/drive/folders/1_mOZLj2bllQ0vJp9F2MDzffHssOeIP0S?usp=sharing)

### mBERT

* Model: bert-base-multilingual-cased
* Classes: Negative, Neutral, Positive
* Model Size: 681.3 MB
* Download: [Google Drive](https://drive.google.com/file/d/1Gc0giR-WwIovpXyYtH6G2UroYrsAtv_k/view?usp=sharing)
ةش
### marbert
* Model: UBC-NLP/MARBERT
* Classes: Negative, Neutral, Positive
* Model Size: 621.2
* Download: [Google Drive](https://drive.google.com/drive/folders/1ZWQWNrOOh-Dip2T2nd3vZG_27jowV4l0)


**Training:** 3 epochs, batch size 32, max length 128, learning rate 5e-5 (best of 2e-5, 3e-5 and 5e-5 on validation macro F1).

| Model | Validation Accuracy | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.7733 | 0.7534 | n/a | n/a |
| mBERT | 0.7870 | 0.7715 | 0.7910 | 0.7789 |

mBERT scores slightly higher than the baseline on validation. Positive is its hardest class (test F1 0.70, compared with 0.82 for Negative and 0.81 for Neutral). Inference takes about 8.9 ms per tweet on a GPU.)

