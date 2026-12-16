# Phase 2 — Semantic Feature Extraction

## Objective

Generate frozen semantic representations for Quran–Hadith
citation relevance classification and support controlled
comparisons with the Phase 1 lexical MLP.

## Preprocessing

- P0: Existing Phase 1 preprocessing.
- P1: Semantic-friendly Arabic preprocessing that preserves
  diacritics and meaningful linguistic information.
- Both variants preserve raw fields and record identifiers.
- Context is extracted before cleaning using the existing
  300-character windows around the target citation.

## Encoder

- Model: intfloat/multilingual-e5-base
- Revision: d128750597153bb5987e10b1c3493a34e5a4502a
- Architecture: XLM-RoBERTa
- Embedding dimension: 768
- Pooling: attention-mask-aware mean pooling
- Normalization: L2
- Maximum sequence length: 512 tokens
- Prefix: query: (applied consistently to all three fields)
- Batch size: 8
- Data type: float32
- Trainable parameters: 0
- Training mode: False
- Default automatic prompt: None

The encoder is frozen and does not learn from dataset labels.
Identical texts within each field are encoded once and reused.

## Feature definitions

Let q, s and c denote the normalized question, citation
and context embeddings.

D = [q, s]

Dimension: 1536

E = [q, s, abs(q-s), q*s, cosine(q,s)]

Dimension: 3073

F = [E, c, cosine(q,c), cosine(s,c)]

Dimension: 3843

Multiplication is element-wise. Cosine similarities are
computed using normalized embeddings.

Genuinely empty contexts are represented by zero vectors,
with corresponding similarities set to zero.

## Dataset

Upstream revision:
d2db5e28253e3cd6da4495c9cd96edda2e6f7c50

| Split | Records | Questions |
|---|---:|---:|
| Train | 3996 | 309 |
| Validation | 961 | 78 |
| Development | 282 | 111 |
| Total | 5239 | 498 |

The existing committed partitions are preserved.

## Generated matrices

| Variant | Feature set | Dimensions |
|---|---|---:|
| P0 | F | 3843 |
| P1 | D | 1536 |
| P1 | E | 3073 |
| P1 | F | 3843 |

Each combination is available for train, val and dev,
producing 12 matrices.

All matrices passed shape, dtype, finite-value and exact
row-alignment checks.

## Extraction audit

| Metric | P0 | P1 |
|---|---:|---:|
| Unique training citations | 2480 | 2937 |
| Truncated training citations | 2 | 31 |
| Truncated validation citations | 0 | 15 |
| Truncated development citations | 0 | 9 |
| Total truncated citations | 2 | 55 |
| Maximum citation tokens | 558 | 2113 |
| Empty text fields | 0 | 0 |

No question or context exceeded the encoder token limit.

P1 citation truncation affects approximately 1.05% of
records, compared with 0.038% for P0.

This is a limitation of the fixed-length encoder.
The experiment measures the complete preprocessing and
encoding pipeline, including differences in truncation.

## Validation

- 214 automated tests passed.
- Real GPU smoke test passed.
- All three embedding cache fields were reused successfully.
- Encoder freezing, pooling and prompt configuration verified.
- All 12 full feature matrices passed integrity checks.
- P0 and P1 both work with the existing lexical FeatureBuilder.
- Both lexical variants produced 20012 columns in the
  original train/validation/development compatibility test.

## Reproduction

From the repository root:

    python -m src.download_data
    python -m src.download_data --verify
    python -m src.prepare_data
    python -m src.extract_semantic_features --device cuda --batch-size 8

Do not use --rewrite-splits.

Install sentence-transformers in addition to the existing
project dependencies.

## Reports

See results/phase2/semantic/:

- feature_validation.csv
- embedding_audit.csv
- environment.json

The large feature matrices and embedding caches are stored
outside Git.

## Limitations

Frozen embeddings have been validated computationally.
Classification improvements have not yet been established.
MLP training and evaluation belong to Member 3.
