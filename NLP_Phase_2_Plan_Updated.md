# NLP Project — Phase 2 Plan (Final Phase)

**Project:** Quran–Hadith Citation Relevance Classification

## 1. Phase 2 objectives

- Optimize the five existing models and investigate and reduce overfitting.
- Implement five Transformer-based approaches to improve semantic understanding and generalization.
- Compare Phase 1 and Phase 2 results using the same evaluation metrics.
- Prepare the final technical report, presentation and GitHub repository.

## 2. Work required from all members

- Document the work already done in Phase 1 before starting Phase 2.
- Research the assigned advanced approach and update the comparative study with relevant research.
- Optimize the existing model, implement the assigned advanced approach and evaluate both.
- Document the methodology, changes, experiments, results and observations throughout Phase 2 using our own wordings.

## 3. Work distribution

### Member 1 — Logistic Regression + AraBERT Cross-Encoder

- Optimize Logistic Regression using regularization, feature selection and class balancing.
- Fully fine-tune AraBERT v0.2 on the question, citation and context for relevance classification. Compare a frozen encoder with full fine-tuning.
- Shared work: improve data splitting and implement question-based cross-validation.

### Member 2 — Naive Bayes + Transformer with BiLSTM and Attention

- Optimize Naive Bayes using smoothing, non-negative feature selection and class imbalance handling.
- Use frozen Transformer token-level embeddings as input to a trainable BiLSTM with attention and a classification layer. Compare with and without attention.
- Shared work: investigate selecting relevant sentences from the surrounding answer context.

### Member 3 — MLP + Hybrid Transformer Neural Classifier

- Optimize the MLP using regularization, fewer input features, number of neurons and early stopping with question-disjoint validation.
- Implement a trainable neural classifier with separate branches for frozen Transformer semantic embeddings and lexical/relationship features from Phase 1. Combine the branches for relevance classification and compare semantic-only and combined inputs.
- Shared work: prepare a reusable embedding pipeline that provides token-level embeddings and attention masks for Member 2, and pooled embeddings for the hybrid model. Coordinate heavy embedding extraction with Member 1 or 5.

### Member 4 — Linear SVM + AraBERT with LoRA

- Optimize Linear SVM using regularization, feature selection and class balancing.
- Apply LoRA to the same AraBERT checkpoint used by Member 1. Compare performance, trainable parameters and computational cost with full fine-tuning.
- Shared work: implement LSA/Truncated SVD for compatible classical models.

### Member 5 — Random Forest + Fine-tuned Transformer Bi-Encoder

- Optimize Random Forest using tree depth, minimum leaf size, minimum split size and feature selection.
- Fine-tune a pretrained sentence Transformer to learn relevance between question and citation representations. Compare the frozen pretrained baseline with one fine-tuning strategy, using an internally validated similarity threshold for classification.
- Shared work: collect final results from the members. Keep this responsibility light because both assigned models require substantial work.

## 4. Shared work and parallel implementation

Keep the Phase 1 pipeline and results. Extend the shared data preparation and evaluation code for both classical and advanced approaches. Add new feature representations separately where needed.

- At the beginning, agree on question-disjoint splits, input formats, evaluation metrics and pretrained checkpoints. Keep the original Phase 1 split for direct comparisons.
- Members 1 and 4 use the same AraBERT checkpoint and input format but train independently. Member 4 does not need to wait for Member 1's trained model.
- Member 3 prepares the frozen embedding pipeline early. Members 1 or 5 can help run the full extraction on their stronger computers. Members 2 and 3 can develop their networks using small sample embeddings in the meantime.
- Members 1 and 5 handle heavy training. Members 2 and 3 use precomputed embeddings, and Member 4 needs to confirm GPU access for LoRA before training.
- Everyone can start optimizing their original models immediately and integrate the relevant shared improvements once ready. SVD is not required for every model and is unsuitable directly before Multinomial Naive Bayes if it produces negative values.
- Fit features and perform balancing using training data only, including within each cross-validation fold. Tune using internal validation, not the reserved development set.
- Final evaluation, visualizations and error analysis are collective responsibilities. Each member evaluates their own models using the shared metrics and submits results in the agreed format.

## 5. Final evaluation and comparison

- Compare training and validation results before and after optimization to investigate overfitting.
- Compare the original, optimized and advanced approaches using Macro-F1 and official question-level F1, along with per-class results.
- Compare all approaches against the majority baseline.
- Compare full fine-tuning against LoRA, and frozen against fine-tuned Bi-Encoder representations. Record training cost and trainable parameters where relevant.
- Investigate whether context and semantic representations improve performance.
- Analyze incorrect predictions and remaining limitations, including the distribution shift between training and development data.

## 6. Technical report

- Before Phase 2: each member writes down their Phase 1 contributions, methodology, experiments and results.
- During Phase 2: each member documents their work step by step, including what was changed, why it was changed and the results obtained.
- After finishing the technical work: collect everyone's written work, agree on the technical report structure, organize the content, remove repetition, unify the formatting and add the overall findings and conclusions.

## 7. Final deliverables

After all members finish their technical work:

- Complete the final evaluation and organize the GitHub repository.
- Assemble and finalize the technical report.
- Prepare the presentation based on the completed work and results.

## 8. Proposed timeline

| Date | Work |
| --- | --- |
| December 10–11 | Document Phase 1, research advanced approaches and agree on shared pipeline changes |
| December 11–14 | Optimize existing models in parallel |
| December 11–16 | Implement advanced approaches in parallel |
| December 10–17 | Continuously document Phase 2 work |
| December 16–17 | Final evaluation, comparison and error analysis |
| December 18 | Finalize technical report and repository |
| December 19 | Prepare presentation and review the project |
| Week starting December 20 | Final discussion |