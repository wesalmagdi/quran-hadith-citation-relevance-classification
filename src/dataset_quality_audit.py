"""Diagnostic dataset quality audit without modifying records."""

import json
from pathlib import Path

import pandas as pd

from src.prepare_data import ROOT, KEY, load_prepared
from src.phase2_preprocessing import preprocess_phase2


OUTPUT = ROOT / "results/phase2/data_quality"

TEXT_FIELDS = [
    "cleaned_question",
    "cleaned_citation",
    "cleaned_context",
]


def load_pool():
    frames = []

    for split in ("train", "val"):
        df = load_prepared(split).copy()
        df["original_split"] = split
        frames.append(df)

    pool = pd.concat(frames, ignore_index=True)

    folds = pd.read_csv(
        ROOT / "results/mlp_baseline/grouped_folds.csv",
        dtype={key: str for key in KEY},
    )

    for key in KEY:
        pool[key] = pool[key].astype("string")
        folds[key] = folds[key].astype("string")

    assert not pool[KEY].isna().any().any()
    assert not folds[KEY].isna().any().any()
    assert not pool.duplicated(KEY).any()
    assert len(pool) == len(folds)

    pool = pool.merge(
        folds[KEY + ["validation_fold"]],
        on=KEY,
        how="left",
        validate="one_to_one",
    )

    assert pool["validation_fold"].notna().all()
    assert set(pool["validation_fold"]) == {1, 2, 3}

    assert pool.groupby("question_id")[
        "validation_fold"
    ].nunique().eq(1).all()

    return pool


def audit_duplicates(df, fields, variant, name):
    grouped = df.groupby(fields, dropna=False)

    summary = grouped.agg(
        records=("label", "size"),
        distinct_labels=("label", "nunique"),
        distinct_questions=("question_id", "nunique"),
        distinct_folds=("validation_fold", "nunique"),
    ).reset_index()

    duplicates = summary[summary["records"] > 1]
    conflicts = duplicates[duplicates["distinct_labels"] > 1]
    cross_fold = duplicates[duplicates["distinct_folds"] > 1]

    duplicates.to_csv(
        OUTPUT / f"{variant}_{name}_duplicates.csv",
        index=False,
    )

    conflicts.to_csv(
        OUTPUT / f"{variant}_{name}_conflicts.csv",
        index=False,
    )

    return {
        "variant": variant,
        "representation": name,
        "duplicate_groups": int(len(duplicates)),
        "rows_in_duplicate_groups": int(
            duplicates["records"].sum()
        ),
        "redundant_rows": int(
            (duplicates["records"] - 1).sum()
        ),
        "conflicting_groups": int(len(conflicts)),
        "rows_in_conflicting_groups": int(
            conflicts["records"].sum()
        ),
        "cross_fold_duplicate_groups": int(len(cross_fold)),
        "rows_in_cross_fold_groups": int(
            cross_fold["records"].sum()
        ),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    pool = load_pool()

    print("Pool records:", len(pool))
    print("Unique questions:", pool["question_id"].nunique())

    print("\nLabel distribution:")
    print(pool["label"].value_counts())

    fold_summary = []

    for fold, df in pool.groupby("validation_fold"):
        fold_summary.append({
            "fold": int(fold),
            "records": len(df),
            "questions": df["question_id"].nunique(),
            "negative": int((df["label"] == 0).sum()),
            "positive": int((df["label"] == 1).sum()),
            "negative_ratio": float(
                (df["label"] == 0).mean()
            ),
            "positive_ratio": float(
                (df["label"] == 1).mean()
            ),
        })

    fold_summary = pd.DataFrame(fold_summary)

    fold_summary.to_csv(
        OUTPUT / "fold_distribution.csv",
        index=False,
    )

    print("\nFold distribution:")
    print(fold_summary.to_string(index=False))

    questions = pool.groupby("question_id").agg(
        records=("label", "size"),
        negative=("label", lambda x: (x == 0).sum()),
        positive=("label", lambda x: (x == 1).sum()),
        distinct_labels=("label", "nunique"),
        validation_fold=("validation_fold", "first"),
    ).reset_index()

    questions.to_csv(
        OUTPUT / "question_distribution.csv",
        index=False,
    )

    question_summary = {
        "records": len(pool),
        "unique_questions": len(questions),
        "mean_records_per_question": float(
            questions["records"].mean()
        ),
        "median_records_per_question": float(
            questions["records"].median()
        ),
        "max_records_per_question": int(
            questions["records"].max()
        ),
        "all_positive_questions": int(
            (questions["negative"] == 0).sum()
        ),
        "all_negative_questions": int(
            (questions["positive"] == 0).sum()
        ),
        "mixed_label_questions": int(
            (questions["distinct_labels"] == 2).sum()
        ),
    }

    with open(
        OUTPUT / "question_summary.json", "w"
    ) as f:
        json.dump(question_summary, f, indent=2)

    print("\nQuestion diversity:")
    print(json.dumps(question_summary, indent=2))

    results = []

    results.append(audit_duplicates(
        pool,
        ["question", "span_text", "context"],
        "raw",
        "full_input",
    ))

    results.append(audit_duplicates(
        pool,
        ["question", "span_text"],
        "raw",
        "question_citation",
    ))

    for variant in ("P0", "P1"):
        clean = preprocess_phase2(pool, variant=variant)

        assert len(clean) == len(pool)

        results.append(audit_duplicates(
            clean,
            TEXT_FIELDS,
            variant,
            "full_input",
        ))

        results.append(audit_duplicates(
            clean,
            TEXT_FIELDS[:2],
            variant,
            "question_citation",
        ))

        results.append(audit_duplicates(
            clean,
            ["cleaned_citation"],
            variant,
            "citation_only",
        ))

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT / "duplicate_summary.csv",
        index=False,
    )

    print("\nDuplicate and conflict audit:")
    print(summary.to_string(index=False))

    print("\nReports saved to:", OUTPUT)
    print("No dataset records were modified.")


if __name__ == "__main__":
    main()
