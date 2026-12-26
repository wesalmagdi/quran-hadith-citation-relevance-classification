# Demo website

Write a question and a Quran verse or Hadith, choose one or more models, and see whether each model calls the citation relevant.

## Run

From the repository root, on the computer where the models are already built:

```
.venv\Scripts\python -m demo.app
```

Open http://127.0.0.1:5000. The site runs only on your computer. Use `--port 5001` if the port is busy.

## Set up on another computer

1. Install the packages: `pip install -r demo/requirements.txt`
2. Prepare the dataset as described in the main README.
3. Build the word-feature models: `python -m demo.build --only lr svm mlp rf nb`
4. For the two E5 models, extract the features and then build them:
   ```
   python -m src.extract_semantic_features --splits train val dev
   python -m demo.build --only semantic_lr e7
   ```

Built models are saved in `artifacts/phase2/demo/`, which Git ignores.

## Fine-tuned models

AraBERT and AraT5v2 are listed but disabled until their checkpoint folders are copied here. Reload the page after copying.

| Model | Folder | Who has it |
|---|---|---|
| AraBERT | `artifacts/phase2/arabert/final` | Rana (Member 5) |
| AraT5v2 | `artifacts/phase2/arat5/final` | Rama (Member 4) |

The AraT5v2 files are public in the Output tab of [Rama's Kaggle notebook](https://www.kaggle.com/code/ramamohamed/arat5?scriptVersionId=384788684), under `repo/artifacts/phase2/arat5/final` (1.5 GB, too large for this repository).

AraBERT also needs `pip install arabert==1.0.1`.

## What the models read

- The models use the frozen project settings, refit on the 4,957 training and validation rows. Nothing was tuned for the demo.
- With a full answer, context is the 300 characters on each side of the citation. If the citation is not found in the text, the first 600 characters are used.
- "Load a dataset example" picks a development row. The models were not trained on it. Its exact citation position is used until you edit the text.

Development macro-F1 of the rebuilt models against the recorded results:

| Model | Rebuilt | Recorded |
|---|---:|---:|
| Logistic Regression | 0.5382 | 0.5382 |
| Linear SVM | 0.5203 | 0.5203 |
| Naive Bayes | 0.5113 | 0.5113 |
| Random Forest | 0.4942 | 0.4934 |
| Tuned MLP (E7) | 0.6442 | 0.6390 |

The Phase 1 MLP uses the saved model if it is present. The semantic Logistic Regression has no development result, because that study used internal data only. The website always shows the recorded scores.
