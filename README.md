# Mental-Health Status Classification from Text

BİL/YAP 470 Machine Learning (TOBB ETÜ, Fall 2026) term project · Cemre İdil Mutlu (241401006)

Seven-class classification of English text statements (Normal, Depression, Suicidal, Anxiety, Bipolar, Stress, Personality disorder). All methods share one leakage-free protocol: the data is cleaned (missing, duplicated and label-conflicting statements removed, 51,055 statements left), one stratified 70/10/20 split with seed 470 is used, features are fitted on training rows only, every method is tuned once on the validation set by macro-F1, and the test set is used once for the selected setting.

## Results (test macro-F1)

| Method | Selected setting | Val | Test |
|---|---|---|---|
| kNN + PCA | PCA 64, k = 15, distance | 0.509 | 0.506 |
| Decision tree | depth 20, unweighted | 0.508 | 0.502 |
| Random forest | min. leaf 3, balanced | 0.664 | 0.663 |
| Hist. gradient boosting | lr 0.05 | 0.699 | 0.706 |
| Logistic regression | 100k 1–2-gram TF-IDF, C = 30 | 0.716 | 0.718 |
| MLP (PyTorch) | [128, 64], lr 3e-4 | 0.710 | 0.698 |
| Linear SVM | 100k 1–2-gram TF-IDF, C = 0.3, balanced | 0.734 | 0.739 |
| MiniLM embeddings + LR | frozen encoder, C = 10 | 0.689 | – (lost on validation) |
| **Fine-tuned MentalBERT** | unweighted, epoch 2 | **0.813** | **0.815** |

Repository: https://github.com/cemr1/bil470-mental-health-classification

Full analysis (per-class results, confusions, class weighting, effect of duplicates, reconciliation with the weekly assignments) is in the report.

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/241401006_final_report.ipynb` | Reproducibility notebook, saved with outputs (Kaggle run). Produces every number, table and figure of the report. |
| `notebooks/U10_deep_finetune.ipynb` | MentalBERT fine-tuning (GPU). Writes `deep_result.json`. |
| `source_blocks.py` | Per-source row counts of the merged Kaggle file (report Table I). Runs in seconds: `python source_blocks.py "Combined Data.csv"`. |
| `results/deep_result.json` | Saved MentalBERT result read by the main notebook. |
| `results/all_methods.json` | Selected setting, validation and test macro-F1 of every classical method and the MLP. |
| `results/numbers.tex`, `results/figures/` | Numbers and figures written by the main notebook. |
| `report/` | LaTeX source of the IEEE report (`main.tex` reads `numbers.tex` and `figures/`). |

## Data

[Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) (S. Sarkar, Kaggle). Licence: Open Database License (ODbL) v1.0 for the database, Database Contents License (DbCL) v1.0 for its contents. The CSV is **not** included in this repository: download `Combined Data.csv` from Kaggle.

## How to run

**On Kaggle (as in the report):** import `notebooks/241401006_final_report.ipynb`, add the dataset above and `results/deep_result.json` as inputs (the notebook finds them under `/kaggle/input/`), turn Internet on (for the sentence-embedding section) and run all cells. No GPU is needed. Runtime is about 25 minutes.

**Locally:**

```bash
pip install -r requirements.txt
# put "Combined Data.csv" and results/deep_result.json next to the notebook
jupyter notebook notebooks/241401006_final_report.ipynb
```

Flags in the first cell:

- `RUN_EMBEDDINGS = True`: computes the MiniLM sentence-embedding baseline (needs internet). If the encoder cannot be loaded, the recorded U9 value is used.
- `RUN_FINETUNE = False`: reads `deep_result.json`. Set it to `True` on a GPU to fine-tune MentalBERT again (about 50 minutes on a T4). The model `mental/mental-bert-base-uncased` is gated on Hugging Face, so request access and set an `HF_TOKEN` secret.

The last section compares every value with the submitted U10 form. On other machines or library versions, small differences (up to about 0.006 macro-F1) can appear in the decision tree, random forest, gradient boosting and logistic regression.

## Note

This is a course research prototype. Its labels come from the communities the texts were collected from, not from clinical assessment, and it must not be used for diagnosis.
