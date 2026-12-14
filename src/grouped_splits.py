"""Audit the original partitions and save three question-grouped folds."""

import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.prepare_data import KEY, ROOT, load_prepared

OUTPUT_DIR = ROOT / "results" / "mlp_baseline"


def summarize(rows):
    return {
        "rows": len(rows),
        "questions": rows.question_id.nunique(),
        "label_counts": rows.label.value_counts().sort_index().to_dict(),
        "relevant_fraction": rows.label.mean(),
    }


def build_grouped_splits():
    partitions = {
        name: load_prepared(name) for name in ("train", "val", "dev")
    }
    expected = {"train": (3996, 309), "val": (961, 78), "dev": (282, 111)}
    rows = pd.concat(partitions.values(), ignore_index=True)
    missing = {
        column: int(rows[column].fillna("").astype(str).str.strip().eq("").sum())
        for column in rows.columns
    }
    required = [*KEY, "question", "span_text", "generated_answer", "span_type", "label"]
    duplicate_keys = int(rows.duplicated(KEY).sum())
    if duplicate_keys or any(missing[column] for column in required):
        raise ValueError("Prepared data contains duplicate citation keys or missing required fields")
    for name, partition in partitions.items():
        if (len(partition), partition.question_id.nunique()) != expected[name]:
            raise ValueError(f"Unexpected size of {name} partition")
        if set(partition.label) != {0, 1}:
            raise ValueError(f"{name} must contain both binary labels")
        fixed_ids = (ROOT / "data" / "splits" / f"{name}_question_ids.txt").read_text(
            encoding="utf-8-sig"
        ).split()
        if set(fixed_ids) != set(partition.question_id):
            raise ValueError(f"{name} differs from its committed question IDs")
    overlaps = {
        f"{left}_{right}": len(set(partitions[left].question_id) & set(partitions[right].question_id))
        for left, right in (("train", "val"), ("train", "dev"), ("val", "dev"))
    }
    if any(overlaps.values()):
        raise ValueError(f"Question overlap across original partitions: {overlaps}")

    pool = pd.concat([partitions["train"], partitions["val"]], ignore_index=True)
    manifest = pool[KEY + ["split"]].rename(columns={"split": "original_split"}).copy()
    manifest.insert(0, "pool_index", pool.index)
    manifest["validation_fold"] = 0
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=7)
    folds = {}
    for fold, (training, validation) in enumerate(
        splitter.split(pool, pool.label, pool.question_id), start=1
    ):
        train, val = pool.iloc[training], pool.iloc[validation]
        if set(train.question_id) & set(val.question_id):
            raise ValueError(f"Question overlap in fold {fold}")
        if set(train.label) != {0, 1} or set(val.label) != {0, 1}:
            raise ValueError(f"Missing class in fold {fold}")
        if manifest.loc[validation, "validation_fold"].ne(0).any():
            raise ValueError("A row was assigned to multiple validation folds")
        manifest.loc[validation, "validation_fold"] = fold
        folds[fold] = {"train": summarize(train), "validation": summarize(val)}
    if manifest.validation_fold.eq(0).any():
        raise ValueError("A row has no validation fold")
    return manifest, {
        "seed": 7,
        "partitions": {name: summarize(partition) for name, partition in partitions.items()},
        "question_overlap": overlaps,
        "duplicate_citation_keys": duplicate_keys,
        "missing_or_blank": missing,
        "folds": folds,
    }


if __name__ == "__main__":
    assignments, audit = build_grouped_splits()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(OUTPUT_DIR / "grouped_folds.csv", index=False)
    (OUTPUT_DIR / "split_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
