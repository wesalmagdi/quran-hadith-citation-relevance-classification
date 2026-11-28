# Literature Review

One entry per paper. Every member adds at least one entry and links it to their model.

| Field | Entry |
|---|---|
| Citation (authors, year, venue) | |
| Task | |
| Dataset | |
| Input | |
| Preprocessing / features | |
| Models | |
| Split | |
| Metric | |
| Reported results | |
| Limitations | |
| Relevance to our project | |
| What we adopt | |
| Added by (member #) | |

---

## Entries

<!-- Copy the table above for each paper. -->

### Member 4 — Linear SVM for Arabic answer selection

| Field | Entry |
|---|---|
| Citation | Torki, Hasanain, and Elsayed (2017). *QU-BIGIR at SemEval 2017 Task 3*. SemEval 2017, pp. 360–364. [Paper](https://aclanthology.org/S17-2059/) |
| Task and dataset | SemEval Task 3, Arabic subtask D. Label and rank candidate answers from Arabic community QA. |
| Input | A new question, a candidate answer, and the original question associated with that answer. |
| Features and model | Lexical cosine and overlap measures, plus word2vec similarity in some runs. A linear SVM predicted relevance and provided ranking scores. |
| Split and metrics | Train the embeddings on organizer training data, tune on development data, and report official test results using ranking and classification metrics. |
| Reported results | The strongest MAP run achieved 59.48 MAP, 62.19 classification F1, and 66.15 accuracy on the paper's 0–100 scale. |
| Limitations and relevance | The official test set contained medical questions. The task ranks candidate answers, whereas our task classifies citations. The scores use different data and evaluation protocols. |
| What we adopt | Linear SVM and lexical similarity as practical baselines for Arabic text-pair relevance. |
