# Member 3 comparative-study contribution

## Frozen multilingual E5 representations

Wang et al. (2024), *Multilingual E5 Text Embeddings: A Technical Report*, describes a multilingual embedding family trained with contrastive text-pair learning and subsequent supervised training. That provides pretrained text representations rather than a citation-relevance classifier for this dataset. Member 2's completed handoff uses `intfloat/multilingual-e5-base`, normalized 768-dimensional field vectors, the classification `query: ` prefix and a 512-token input limit.

In this study, E5 stays frozen and an MLP learns the task decision. P1-D provides question/citation vectors; E adds explicit pair interactions; F also adds context. General multilingual representation quality does not guarantee success on the specific question–religious-citation relevance labels. The study tests that question empirically rather than assuming a semantic representation must win.

## MLP capacity and regularization

The original 64-unit lexical model had perfect recorded training Macro-F1 and a lower validation score. The controlled comparison keeps its optimizer/settings fixed while varying preprocessing and representation. A smaller semantic input changes the model's parameter count even when the hidden size stays 64, so lexical-versus-semantic comparisons are complete-pipeline comparisons.

The predeclared E7 search tests 32/64 units and stronger L2 regularization, with custom question-disjoint early stopping as an alternative. sklearn's built-in validation split does not enforce the dataset's question grouping. The implementation therefore uses an explicit grouped inner set and restores the best incremental checkpoint, then refits a fixed selected epoch budget. The original baseline remains a fallback, and resampling is confined to training.

## What the measured study supports

The reported outer-CV table does not show a universal semantic advantage. Context improves the P1 semantic model relative to question/citation-only semantic inputs, while the full nested semantic procedure scores lower than the lexical baseline in outer CV. The final frozen E7 model improves ordinary and official scores on the previously examined development set relative to the freshly reproduced E1, with only a small official-score margin above the majority baseline. Both favorable and unfavorable results are retained.

These outcomes do not establish that the general pretrained encoder is unsuitable, that preserving diacritics is intrinsically harmful, or that overfitting is solved. Domain/task mismatch, representation geometry and distribution shift are possible explanations requiring further controlled evidence. The planned fine-tuned AraT5v2 and AraBERT systems provide later empirical comparisons, with their own tokenizers/pretraining/preprocessing differences acknowledged.

## Primary references

- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., and Wei, F. (2024). [Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672).
- [Official multilingual-e5-base model card](https://huggingface.co/intfloat/multilingual-e5-base).
- [Scikit-learn 1.5.2 MLPClassifier documentation](https://scikit-learn.org/1.5/modules/generated/sklearn.neural_network.MLPClassifier.html).
- [Official IslamicEval 2026 repository and scorer](https://github.com/Watheq9/IslamicEval2026).
