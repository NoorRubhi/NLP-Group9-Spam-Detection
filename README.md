# Spam or Not Spam? Does Training on Misspelled Messages Make TF-IDF and Sentence-Embedding Classifiers More Robust?

ARTI 404 Natural Language Processing, Section 2 | Group 9 | Option 1: Spam Detection
Instructor: Dr. Hayat Alfaghum

**Team:** Noor Ribhi Almahuzi (2230002143, leader), Uroob Khalid Bin Rubayan (2230003300), Jana Abdullah Alamer (2230002669), Rawaa Adnan Alhassoon (2230003768)

## What this project does
The notebook takes a short SMS message and returns **Spam** or **Not spam** with a confidence score.

**Experimental question:** does adding artificially misspelled copies of the *training* messages (noise-aware training)
improve the robustness of TF-IDF and pretrained sentence-embedding classifiers, compared with training on clean messages only?

| | Clean-only training (control) | Augmented training (clean + noisy copies) |
|---|---|---|
| TF-IDF + logistic regression | model 1 | model 2 |
| all-MiniLM-L6-v2 embeddings + logistic regression | model 3 | model 4 |

All four models are scored on the same clean and noisy test messages (accuracy, macro F1, spam recall).
Noisy copies are made only from training messages (seed 43); the noisy test set uses seed 42.

## Results (833 test messages, 123 spam)
| Model | Clean accuracy | Clean macro F1 | Clean spam recall | Noisy accuracy | Noisy macro F1 | Noisy spam recall | Noisy missed spam / false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR, clean-only | 0.9868 | 0.9729 | 0.9187 | 0.9796 | 0.9582 | 0.8943 | 13 / 4 |
| TF-IDF + LR, augmented | 0.9880 | 0.9755 | 0.9268 | 0.9808 | 0.9605 | 0.8943 | 13 / 3 |
| MiniLM + LR, clean-only | 0.9856 | 0.9704 | 0.9106 | 0.9724 | 0.9457 | 0.9187 | 10 / 13 |
| MiniLM + LR, augmented | 0.9760 | 0.9503 | 0.8699 | 0.9712 | 0.9408 | 0.8618 | 17 / 7 |

Augmentation changed very little for TF-IDF. For MiniLM it narrowed the clean-to-noisy drop and cut false alarms,
but clean macro F1 and spam recall fell. Full tables and the error analysis are in the notebook and the report.

## How to run (Google Colab)
1. Upload `Group9_Spam_Detection.ipynb` to Colab (or open it from GitHub).
2. Choose **Runtime > Restart session and run all**.
3. The Data section downloads the UCI SMS Spam Collection automatically.
   If the download fails, download the zip from https://archive.ics.uci.edu/dataset/228/sms+spam+collection,
   unzip it, and put the file `SMSSpamCollection` in a folder called `data` next to the notebook.
4. The **Try it** section (section 6) predicts new messages without retraining:
   `predict_message("your message", method="MiniLM + LR", training="augmented")`.

Local use (Jupyter): `pip install -r requirements.txt`, then open the notebook.

## Files
- `Group9_Spam_Detection.ipynb`: the full notebook with saved outputs
- `requirements.txt`: package versions printed in the notebook's Setup cell
- `results/`: results tables and figures written by the notebook

## Reproducibility
Seed 42 is used for the split, the test noise and the models; seed 43 for the training noise.
The clean-only models reproduce the numbers from our earlier baseline run exactly.

## Credits
Data: Almeida et al. (2011), UCI SMS Spam Collection. Libraries: scikit-learn, sentence-transformers, pandas, NumPy, matplotlib, seaborn.
Model weights: `sentence-transformers/all-MiniLM-L6-v2`. Code style follows the course labs (Lab 4, Lab 5, Lab 12).
AI assistance: the notebook was drafted with help from Claude (Anthropic); the team ran and checked it.
