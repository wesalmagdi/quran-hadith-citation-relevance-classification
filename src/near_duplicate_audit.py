"""Diagnostic near-duplicate audit using character TF-IDF."""

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from src.dataset_quality_audit import load_pool, OUTPUT
from src.phase2_preprocessing import preprocess_phase2
from src.prepare_data import KEY


THRESHOLDS = (0.90, 0.95, 0.98)
BATCH_SIZE = 128


def find_pairs(texts, folds, labels, question_ids, mode):
    texts = list(texts)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        dtype=np.float32,
        norm="l2",
    )

    X = vectorizer.fit_transform(texts)

    pairs = []

    for start in range(0, len(texts), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(texts))

        similarities = (
            X[start:stop] @ X.T
        ).tocoo()

        for i, j, score in zip(
            similarities.row,
            similarities.col,
            similarities.data,
        ):
            i = start + int(i)
            j = int(j)

            if j <= i:
                continue

            if score < min(THRESHOLDS):
                continue

            # Exact duplicates were audited separately.
            if texts[i] == texts[j]:
                continue

            pairs.append({
                "row_a": i,
                "row_b": j,
                "similarity": min(float(score), 1.0),
                "cross_fold": bool(folds[i] != folds[j]),
                "same_question": bool(
                    question_ids[i] == question_ids[j]
                ),
                "different_labels": (
                    bool(labels[i] != labels[j])
                    if mode != "question"
                    else None
                ),
            })

    return pd.DataFrame(
        pairs,
        columns=[
            "row_a",
            "row_b",
            "similarity",
            "cross_fold",
            "same_question",
            "different_labels",
        ],
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    pool = preprocess_phase2(
        load_pool(), variant="P1"
    ).reset_index(drop=True)

    summaries = []

    representations = {
        "question": ["cleaned_question"],
        "question_citation": [
            "cleaned_question",
            "cleaned_citation",
        ],
        "full_input": [
            "cleaned_question",
            "cleaned_citation",
            "cleaned_context",
        ],
    }

    for mode, fields in representations.items():
        print(f"\nAuditing: {mode}")

        if mode == "question":
            df = pool.drop_duplicates(
                "question_id"
            ).reset_index(drop=True)
        else:
            df = pool.copy()

        texts = df[fields].agg(
            " [FIELD] ".join, axis=1
        )

        pairs = find_pairs(
            texts,
            df["validation_fold"].to_numpy(),
            df["label"].to_numpy(),
            df["question_id"].to_numpy(),
            mode,
        )

        for side in ("a", "b"):
            indices = pairs[f"row_{side}"].to_numpy(
                dtype=int
            )

            for key in KEY:
                pairs[f"{key}_{side}"] = (
                    df.iloc[indices][key].to_numpy()
                )

        pairs = pairs.sort_values(
            "similarity", ascending=False
        )

        pairs.to_csv(
            OUTPUT / f"P1_{mode}_near_duplicates.csv",
            index=False,
        )

        for threshold in THRESHOLDS:
            selected = pairs[
                pairs["similarity"] >= threshold
            ]

            cross_fold = selected[
                selected["cross_fold"]
            ]

            summaries.append({
                "representation": mode,
                "threshold": threshold,
                "similar_pairs": len(selected),
                "cross_fold_pairs": len(cross_fold),
                "different_question_pairs": int(
                    (~selected["same_question"]).sum()
                ),
                "different_label_pairs": (
                    int(
                        selected[
                            "different_labels"
                        ].eq(True).sum()
                    )
                    if mode != "question"
                    else None
                ),
            })

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        OUTPUT / "near_duplicate_summary.csv",
        index=False,
    )

    print("\nNear-duplicate summary:")
    print(summary.to_string(index=False))

    print("\nNo records were modified.")


if __name__ == "__main__":
    main()
