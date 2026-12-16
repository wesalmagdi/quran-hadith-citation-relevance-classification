"""Audit P0 and P1 across the frozen dataset partitions."""

import json
import pandas as pd

from src.prepare_data import ROOT, KEY, load_prepared
from src.phase2_preprocessing import preprocess_phase2
from src.preprocessing import tokenize_arabic


OUTPUT_DIR = ROOT / "results" / "phase2" / "preprocessing"

FIELDS = [
    "cleaned_question",
    "cleaned_citation",
    "cleaned_context",
]


def vocabulary_size(texts):
    return len({
        token
        for text in texts
        for token in tokenize_arabic(text)
    })


def audit_partition(split):
    raw = load_prepared(split)

    p0 = preprocess_phase2(raw, "P0")
    p1 = preprocess_phase2(raw, "P1")

    if raw.duplicated(KEY).any():
        raise ValueError(f"Duplicate keys in {split}")

    for processed in (p0, p1):
        pd.testing.assert_frame_equal(
            raw, processed[raw.columns]
        )

    records = []

    for field in FIELDS:
        changed = int((p0[field] != p1[field]).sum())

        records.append({
            "split": split,
            "field": field,
            "rows": len(raw),
            "changed_rows": changed,
            "changed_percentage": round(
                100 * changed / len(raw), 2
            ),
            "p0_empty": int(p0[field].eq("").sum()),
            "p1_empty": int(p1[field].eq("").sum()),
            "p0_vocabulary": vocabulary_size(p0[field]),
            "p1_vocabulary": vocabulary_size(p1[field]),
            "p0_mean_chars": round(
                p0[field].str.len().mean(), 2
            ),
            "p1_mean_chars": round(
                p1[field].str.len().mean(), 2
            ),
        })

    return records, {
        "rows": len(raw),
        "questions": raw.question_id.nunique(),
        "raw_columns_preserved": True,
        "duplicate_keys": 0,
    }


def main():
    records = []
    summary = {}

    for split in ("train", "val", "dev"):
        metrics, checks = audit_partition(split)
        records.extend(metrics)
        summary[split] = checks

    results = pd.DataFrame(records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_DIR / "preprocessing_audit.csv",
        index=False
    )

    (OUTPUT_DIR / "integrity_checks.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(results.to_string(index=False))
    print("\nIntegrity checks:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
