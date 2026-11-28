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


### Enhanced Multinomial Naive Bayes for Arabic citation relevance

| Field | Entry |
|---|---|
| Citation | Mohammad, A. H., Alwada'n, T., and Al-Momani, O. (2016). *Arabic Text Categorization Using Support Vector Machine, Naïve Bayes and Neural Network*. GSTF Journal on Computing, 5(1), 108–115. [Paper](https://doi.org/10.7603/s40601-016-0016-9). |
| Task and dataset | Arabic topic classification using 1,400 news documents across eight balanced categories, including Religion. |
| Input | Individual Arabic documents represented by numerical term vectors. |
| Preprocessing / features | Discusses document cleaning, stemming, dimensionality reduction, Chi-square feature selection, term frequency and TF-IDF weighting. The exact experimental NB feature configuration is not fully specified. |
| Models | SVM, Naive Bayes and MLP. Section 6 describes count-based Naive Bayes with additive smoothing, corresponding to Multinomial Naive Bayes. |
| Split and metrics | 880 training documents and 520 test documents. Precision, recall and F1. |
| Reported NB results | Average precision: 0.754; average recall: 0.759; average F1: 0.756. Religion-category precision: 0.791; recall: 0.721; F1: 0.754. |
| Limitations and relevance | The paper investigates balanced Arabic document-topic classification, while our project addresses imbalanced binary citation relevance. Its published scores provide research context but are not directly comparable to our results. |
| What we adopt | Multinomial Naive Bayes, additive smoothing, term-based representations and feature selection. |
| Proposed enhancements | Quran-specific Arabic preprocessing, separate question and citation representations, word and character similarity, relationship features, surrounding answer context, smoothing optimization, alternative class priors, Chi-square feature ranking, optional Alef normalization and validation-based decision threshold optimization. |
| Experimental approach | Establish a paper-inspired count-based baseline, compare the shared A/B/C feature configurations, and evaluate additional enhancements using the fixed internal validation partition. Freeze the selected configuration before final refitting and reserved development evaluation. |
| Added by | Member 2 |


### Small MLP for Arabic text classification

| Field | Entry |
|---|---|
| Citation | Mohammad, A. H., Alwada'n, T., and Al-Momani, O. (2016). *Arabic Text Categorization Using Support vector machine, Naïve Bayes and Neural Network*. GSTF Journal on Computing, 5(1), 108–115. [Paper](https://link.springer.com/article/10.7603/s40601-016-0016-9) · [PDF](https://link.springer.com/content/pdf/10.7603/s40601-016-0016-9.pdf) |
| Task and dataset | Arabic topic classification using 1,400 news documents across eight balanced categories. |
| Input | One Arabic document represented by a numerical term vector. |
| Preprocessing / features | Discusses cleaning, stemming, term selection, and weighting methods including TF-IDF. The exact experimental feature pipeline is not fully specified. |
| Models | SVM, Naïve Bayes, and a feedforward MLP. The MLP uses tanh in its hidden layer and compares 400-input and 600-input configurations. |
| Split and metrics | 880 training documents and 520 test documents. Reports precision, recall, and F1. |
| Reported results | Average F1: SVM 0.775 and NB 0.756, MLP 0.668804 with 400 inputs and 0.698137 with 600 inputs. SVM performed best in this study. |
| Limitations and relevance | Its balanced document-topic task differs from our imbalanced, binary question–citation task. It provides an Arabic example of the MLP approach, but its scores are not directly comparable with ours. |
| What we adopt | An MLP as a basic Arabic classifier, adapted to the team's shared question/citation features. Our notebook compares A/B/C using 32 hidden neurons, then tests 64 neurons, stronger regularization, and training-only oversampling on the best initial feature version. Our ReLU/Adam implementation adapts the approach rather than reproducing the paper's settings.|

### Linear SVM for Arabic answer selection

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