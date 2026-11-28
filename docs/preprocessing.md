# Arabic Preprocessing and Character Similarity

## 1. Purpose

This module provides shared Arabic text preprocessing and character-level similarity features for the Quran and Hadith Citation Relevance Classification project.

All classifiers should use the same preprocessing policy and feature extraction configuration to ensure fair comparisons.

## 2. Implementation Files

| File | Responsibility |
|---|---|
| `src/preprocessing.py` | Arabic cleaning, tokenization and DataFrame preprocessing |
| `src/similarity.py` | Character TF-IDF cosine similarity |
| `tests/test_preprocessing.py` | Preprocessing unit and integration tests |
| `tests/test_similarity.py` | Character similarity unit tests |
| `notebooks/preprocessing_analysis.ipynb` | Exploratory analysis and experimental verification |

## 3. Preprocessing Policy

The default cleaning implementation performs:

- Unicode NFC normalization.
- Arabic diacritic removal.
- Selected Quranic annotation mark removal.
- Arabic Subscript Alef (U+0656) removal, while preserving meaningful Hamza marks.
- Tatweel removal.
- Directional control character removal.
- Encoded line-break removal.
- Known citation annotation marker removal.
- Whitespace normalization.

The default implementation preserves:

- Hamza and Alef variants.
- Negation words.
- Numbers.
- Short Arabic words.
- Punctuation in cleaned strings.
- Original text and annotation metadata.

Stopword removal, stemming and lemmatization are intentionally excluded.

Optional Alef normalization is available for controlled experiments and is disabled by default.

## 4. Public Interface

### clean_arabic(text, normalize_alef=False)

Accepts a string and returns its cleaned representation.

Raises `TypeError` for non-string inputs.

### tokenize_arabic(text)

Tokenizes text using Unicode letter, number and combining-mark categories. Punctuation acts as a token boundary.

Cleaning and tokenization are separate operations.

### preprocess_dataframe(df, normalize_alef=False)

Accepts the prepared DataFrame produced by the shared data preparation pipeline.

Required input columns:

| Input | Generated output |
|---|---|
| question | cleaned_question |
| span_text | cleaned_citation |
| context | cleaned_context |

Returns a new DataFrame while preserving the original columns, row order, indices, identifiers, labels and annotation offsets.

Empty cleaned questions and citations are rejected. Empty contexts are permitted, but missing or non-string text values are invalid.

Context must be extracted before preprocessing because cleaning changes character positions.

For prepared rows, retain `generated_answer`, `span_start`, `span_end`,
`context_before` and `context_after` when calling `preprocess_dataframe`.
The cleaner uses these original positions to remove the portions of known
annotation tags that intersect the context windows, including tags cut by
the 300-character boundaries. It does not guess from words such as `start`.
Raw contexts, answers, citation text and offsets remain unchanged. If source
metadata is absent, ordinary string cleaning still works, but partial tag
removal cannot be guaranteed. Inconsistent source metadata is rejected.

## 5. Character Similarity

The `CharacterSimilarity` class calculates row-wise cosine similarity between question and citation TF-IDF vectors.

Default configuration:

- Character analyzer.
- Character n-grams of lengths 3–5.
- L2 normalization.
- Float64 numerical representation.
- Shared vocabulary for questions and citations.

The vectorizer must be fitted exclusively on training data during model selection. Validation and development data must only be transformed using the fitted vectorizer.

Repeated documents are retained in the fitting corpus.

Each question–citation pair produces one non-negative similarity score between 0 and 1.

Zero-vector comparisons return zero.

The implementation uses sparse element-wise multiplication rather than constructing an all-pairs similarity matrix.

## 6. Feature Pipeline Integration

The expected processing order is:

1. Load the prepared dataset.
2. Apply DataFrame preprocessing.
3. Fit feature extractors on the training partition.
4. Transform training, validation and development partitions.
5. Assemble the shared feature matrices.
6. Train and evaluate classifiers.

Feature A uses cleaned question and citation text.

Feature B includes character similarity alongside the other relationship and metadata features.

Feature C additionally incorporates cleaned surrounding context.

Gold relevance labels, identifiers and annotation offsets must not be included as model input features.

## 7. Experimental Findings

The preprocessing analysis covers 3,996 internal training citation records.

| Text category | Original vocabulary | Cleaned vocabulary |
|---|---:|---:|
| Questions | 2,131 | 2,101 |
| Quranic citations | 5,878 | 4,158 |
| Hadith citations | 9,148 | 5,700 |
| Context | 33,997 | 27,233 |

The context vocabulary above reflects the follow-up fixes. Existing saved
notebook outputs predate those fixes; restart the kernel and run all cells
to refresh them before committing the notebook again.

Context cleaning preserves all training contexts while removing the observed annotation artifacts.

The question leakage audit found no overlapping question identifiers, exact raw question texts or exact cleaned question texts across the training, validation and development partitions.

Duplicate and conflicting-label citation records are retained rather than automatically removed or relabeled.

Relevant citations exhibit higher mean character similarity in the training partition. However, character similarity alone is insufficient for determining relevance.

## 8. Testing and Reproducibility

The complete project test suite contains 113 passing tests after the review fixes:

| Component | Tests |
|---|---:|
| Data preparation | 31 |
| Original preprocessing | 37 |
| Character similarity | 13 |
| Annotation removal | 8 |
| DataFrame preprocessing | 15 |
| Review regression tests | 9 |
| Total | 113 |

The updated 113-test suite was verified with Python 3.12.14. The original
104-test suite had the following recorded environments; the follow-up fixes
have not been independently rerun in those environments:

| Component | Environment 1 | Environment 2 |
|---|---|---|
| Python | 3.11.16 | 3.13.18 |
| Unicode database | 14.0.0 | 15.1.0 |
| Passing tests | 104 | 104 |

Run the complete suite using `python -m pytest -q`.

The analysis notebook uses committed question split manifests rather than temporary split files. Generate the prepared dataset before executing the notebook.

`tests/test_preprocessing_fixes.py` covers the missing vowel mark, all possible
cuts through each known annotation tag, preservation of ordinary words and
unknown tags, raw-column preservation, idempotence and invalid source metadata.
The duplicate `test_related_words` definition was removed without changing
the character similarity implementation.

## 9. Limitations

- Diacritic removal can introduce lexical ambiguity.
- Character similarity measures orthographic overlap rather than semantic relevance.
- Duplicate citations may have different relevance labels depending on their questions or contexts.
- Exact-text leakage checks do not exclude every possible semantic overlap.
- Feature effectiveness must be established through validation experiments.
- Final integration with the shared feature extraction pipeline remains subject to team coordination.

## 10. Usage Example

```python
from src.prepare_data import load_prepared
from src.preprocessing import preprocess_dataframe
from src.similarity import CharacterSimilarity

train = preprocess_dataframe(
    load_prepared("train")
)

val = preprocess_dataframe(
    load_prepared("val")
)

char_model = CharacterSimilarity(
    ngram_range=(3, 5)
)

char_model.fit(
    train["cleaned_question"],
    train["cleaned_citation"]
)

train_scores = char_model.transform(
    train["cleaned_question"],
    train["cleaned_citation"]
)

val_scores = char_model.transform(
    val["cleaned_question"],
    val["cleaned_citation"]
)
```

The resulting similarity arrays contain one score per
question-citation pair.

Expected shapes:

- Training: (3996,)
- Validation: (961,)

Do not refit the character vectorizer on validation data.
