"""Load, join, audit, extract context and split the IslamicEval 2026 Task 4 data (Member 1).

Run from the repository root:

    python src/prepare_data.py                    # verifies the split against data/splits/
    python src/prepare_data.py --rewrite-splits   # deliberately overwrite the committed split

Outputs:
    data/processed/prepared.tsv          one row per Task 4 citation (all three partitions)
    data/processed/val_reference.tsv     gold TSV for the internal validation set (official scorer format)
    data/splits/*_question_ids.txt       fixed question IDs per partition (committed; only written if
                                         missing, otherwise verified and left untouched)
    data/splits/split_manifest.json      split settings and counts
    results/data_audit.json              audit numbers (reserved dev label distribution withheld)

Other members load the prepared data with:

    from src.prepare_data import load_prepared
    df = load_prepared()            # all rows
    train = load_prepared("train")  # one partition: "train", "val" or "dev"
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.json"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
AUDIT_PATH = ROOT / "results" / "data_audit.json"
PREPARED_PATH = PROCESSED_DIR / "prepared.tsv"

TSV_COLUMNS = ["question_id", "Response_ID", "Annotation_ID", "span_type", "span_text", "relevance_label"]
KEY = ["question_id", "Response_ID", "Annotation_ID"]
SPAN_TYPES = {"Ayah", "matn"}


# --------------------------------------------------------------------------- loading


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_raw():
    """Read the four raw Task 4 files from data/raw/ without changing ID types."""
    train = pd.read_json(RAW_DIR / "train.jsonl", lines=True, dtype=False)
    dev = pd.read_json(RAW_DIR / "dev.jsonl", lines=True, dtype=False)
    gold_train = pd.read_csv(RAW_DIR / "train_task_4.tsv", sep="\t", dtype=str, keep_default_na=False)
    gold_dev = pd.read_csv(RAW_DIR / "dev_task_4.tsv", sep="\t", dtype=str, keep_default_na=False)
    return train, dev, gold_train, gold_dev


# --------------------------------------------------------------------------- audit helpers


def map_label(value: str) -> int:
    """Map the raw relevance label to binary: 0 -> 0, 1/2 -> 1 (same rule as the official scorer)."""
    value = str(value).strip()
    if value in {"0", "0.0"}:
        return 0
    if value in {"1", "1.0", "2", "2.0"}:
        return 1
    raise ValueError(f"Unsupported relevance_label {value!r}")


def audit_tsv(df: pd.DataFrame, name: str, reserved: bool = False) -> dict:
    """Check schema, missing values, duplicate keys, labels and span types of one Task 4 TSV.

    Raises ValueError on: wrong columns, blank identifiers, blank citation text, blank or
    unexpected span types, unsupported labels, or duplicate keys.

    `reserved=True` (the dev set) still validates the labels but leaves their distribution
    out of the returned audit, so reserved labels are never published.
    """
    if list(df.columns) != TSV_COLUMNS:
        raise ValueError(f"{name}: columns {list(df.columns)} != expected {TSV_COLUMNS}")

    empty = {c: int((df[c].fillna("").astype(str).str.strip() == "").sum()) for c in df.columns}
    if any(empty[c] for c in KEY):
        raise ValueError(f"{name}: blank identifiers {empty}")
    if empty["span_text"]:
        raise ValueError(f"{name}: {empty['span_text']} rows with blank span_text (citation)")
    if empty["span_type"]:
        raise ValueError(f"{name}: {empty['span_type']} rows with blank span_type")

    span_types = df["span_type"].value_counts().to_dict()
    unexpected_types = sorted(set(span_types) - SPAN_TYPES)
    if unexpected_types:
        raise ValueError(f"{name}: unexpected span types {unexpected_types}; expected {sorted(SPAN_TYPES)}")

    labels = df["relevance_label"].value_counts().sort_index().to_dict()
    unsupported = sorted(set(labels) - {"0", "1", "2", "0.0", "1.0", "2.0"})
    if unsupported:
        raise ValueError(f"{name}: unsupported labels {unsupported}")

    duplicates = int(df.duplicated(KEY).sum())
    if duplicates:
        raise ValueError(f"{name}: {duplicates} duplicate keys {KEY}")

    result = {
        "rows": len(df),
        "questions": int(df["question_id"].nunique()),
        "responses": int(df["Response_ID"].nunique()),
        "empty_values": empty,
        "duplicate_keys": duplicates,
        "span_type_counts": {str(k): int(v) for k, v in span_types.items()},
    }
    if reserved:
        result["labels"] = "validated (0/1/2 only); distribution withheld for the reserved set"
    else:
        result["raw_label_counts"] = {str(k): int(v) for k, v in labels.items()}
        result["legacy_label_2_count"] = int(df["relevance_label"].isin(["2", "2.0"]).sum())
    return result


def normalize_question(text: str) -> str:
    """Light normalization used only to detect identical question text under different IDs."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip()


# --------------------------------------------------------------------------- join + context


def find_span_offsets(annotations: list, annotation_id: str, span_type: str) -> tuple[int, int]:
    """Return (start, exclusive end) of the segment of `span_type` inside annotation `annotation_id`.

    Raises ValueError unless exactly one annotation and exactly one matching segment exist.
    """
    matches = [a for a in annotations if str(a.get("annotation_id")).strip() == str(annotation_id).strip()]
    if len(matches) != 1:
        raise ValueError(f"annotation {annotation_id}: {len(matches)} matches")
    segments = [s for s in matches[0].get("segments", []) if s.get("type") == span_type]
    if len(segments) != 1:
        raise ValueError(f"annotation {annotation_id} / {span_type}: {len(segments)} segments")
    return int(segments[0]["span_start"]), int(segments[0]["span_end"])


def extract_context(answer: str, start: int, end: int, before: int, after: int) -> tuple[str, str]:
    """Return the raw text `before` chars before and `after` chars after answer[start:end].

    The target span itself is excluded; windows are trimmed at the document boundaries.
    """
    if not (0 <= start < end <= len(answer)):
        raise ValueError(f"invalid offsets start={start} end={end} len={len(answer)}")
    return answer[max(0, start - before):start], answer[end:end + after]


def join_and_extract(gold: pd.DataFrame, responses: pd.DataFrame, before: int, after: int) -> tuple[pd.DataFrame, dict]:
    """Join TSV citations to their JSONL response (many-to-one) and add offsets + context."""
    responses = responses.rename(columns={"id": "Response_ID"})
    if responses.duplicated(["Response_ID", "question_id"]).any():
        raise ValueError("JSONL has duplicate (id, question_id) pairs")

    merged = gold.merge(
        responses[["Response_ID", "question_id", "question", "generated_answer", "annotations"]],
        on=["Response_ID", "question_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} TSV rows have no matching JSONL response")

    blank_questions = int((merged["question"].fillna("").astype(str).str.strip() == "").sum())
    if blank_questions:
        raise ValueError(f"{blank_questions} citations have a missing or blank question")
    if (merged["span_text"].fillna("").astype(str).str.strip() == "").any():
        raise ValueError("citations with missing or blank span_text")
    # Empty surrounding context is allowed (a citation can start or end its answer).

    starts, ends, ctx_before, ctx_after, issues = [], [], [], [], []
    for row in merged.itertuples(index=False):
        try:
            start, end = find_span_offsets(row.annotations, row.Annotation_ID, row.span_type)
            b, a = extract_context(row.generated_answer, start, end, before, after)
        except ValueError as error:
            issues.append({"key": [row.question_id, row.Response_ID, row.Annotation_ID], "error": str(error)})
            start = end = -1
            b = a = ""
        starts.append(start)
        ends.append(end)
        ctx_before.append(b)
        ctx_after.append(a)

    if issues:
        raise ValueError(f"{len(issues)} annotation/offset problems, e.g. {issues[:3]}")

    merged = merged.drop(columns=["_merge", "annotations"])
    merged["span_start"] = starts
    merged["span_end"] = ends
    merged["context_before"] = ctx_before
    merged["context_after"] = ctx_after
    merged["context"] = [f"{b} {a}".strip() for b, a in zip(ctx_before, ctx_after)]
    merged["label"] = merged["relevance_label"].map(map_label)

    answer_text = [ans[s:e] for ans, s, e in zip(merged["generated_answer"], starts, ends)]
    stats = {
        "unmatched_rows": unmatched,
        "blank_questions": blank_questions,
        "annotation_offset_issues": len(issues),
        "span_text_differs_from_answer": int(sum(t != a for t, a in zip(merged["span_text"], answer_text))),
        "empty_context_before": int((merged["context_before"] == "").sum()),
        "empty_context_after": int((merged["context_after"] == "").sum()),
        "label_counts": {str(k): int(v) for k, v in merged["label"].value_counts().sort_index().items()},
    }
    return merged, stats


# --------------------------------------------------------------------------- splits


def sort_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row order: question, response, annotation (numeric when possible)."""
    order = df.assign(_ann=pd.to_numeric(df["Annotation_ID"], errors="coerce"))
    return order.sort_values(["question_id", "Response_ID", "_ann", "Annotation_ID"]).drop(columns="_ann").reset_index(drop=True)


def make_splits(train_df: pd.DataFrame, dev_df: pd.DataFrame, seed: int, val_size: float) -> tuple[pd.DataFrame, dict, dict]:
    """Exclude train questions that occur in dev, then split the pool 80/20 by question groups."""
    dev_questions = set(dev_df["question_id"])
    shared = set(train_df["question_id"]) & dev_questions
    excluded_mask = train_df["question_id"].isin(shared)
    pool = sort_key_frame(train_df[~excluded_mask])

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(pool, groups=pool["question_id"]))
    pool["split"] = "train"
    pool.loc[val_idx, "split"] = "val"

    dev = sort_key_frame(dev_df)
    dev["split"] = "dev"
    combined = pd.concat([pool, dev], ignore_index=True)

    ids = {s: set(combined.loc[combined["split"] == s, "question_id"]) for s in ["train", "val", "dev"]}
    for a, b in [("train", "val"), ("train", "dev"), ("val", "dev")]:
        if ids[a] & ids[b]:
            raise AssertionError(f"question overlap between {a} and {b}: {len(ids[a] & ids[b])}")
    for s in ["train", "val"]:
        if combined.loc[combined["split"] == s, "label"].nunique() < 2:
            raise AssertionError(f"{s} split is missing a class")

    info = {
        "shared_train_dev_questions": len(shared),
        "excluded_train_rows": int(excluded_mask.sum()),
        "retained_pool_rows": len(pool),
        "partitions": {
            s: {
                "rows": int((combined["split"] == s).sum()),
                "questions": len(ids[s]),
                # Dev label counts are deliberately not reported (reserved set).
                **({"label_counts": {str(k): int(v) for k, v in combined.loc[combined["split"] == s, "label"].value_counts().sort_index().items()}} if s != "dev" else {}),
            }
            for s in ["train", "val", "dev"]
        },
    }
    return combined, info, ids


# --------------------------------------------------------------------------- split protection

SPLIT_NAMES = ("train", "val", "dev")
MANIFEST_NAME = "split_manifest.json"


def build_manifest(seed: int, val_size: float, split_info: dict) -> dict:
    return {
        "seed": seed,
        "method": "GroupShuffleSplit(groups=question_id) on the retained training pool",
        "validation_size": val_size,
        **split_info,
    }


def read_split_ids(splits_dir: Path) -> dict | None:
    """Return the committed question IDs per split, or None if no split files exist yet.

    Raises ValueError if only some of the split files exist.
    """
    paths = {s: splits_dir / f"{s}_question_ids.txt" for s in SPLIT_NAMES}
    present = [s for s, p in paths.items() if p.exists()]
    if not present:
        return None
    if len(present) != len(SPLIT_NAMES):
        raise ValueError(f"incomplete split files in {splits_dir}: found {present}, expected {list(SPLIT_NAMES)}")
    return {s: set(p.read_text(encoding="utf-8").split()) for s, p in paths.items()}


def check_or_write_splits(ids: dict, manifest: dict, splits_dir: Path, rewrite: bool = False) -> str:
    """Protect the committed split manifests.

    - No split files yet: write them and return "created".
    - Split files exist and match the regenerated split: leave them untouched, return "verified".
    - Split files exist and differ: raise ValueError (nothing is overwritten), unless
      `rewrite=True` was passed deliberately, in which case overwrite and return "rewritten".
    """
    splits_dir.mkdir(parents=True, exist_ok=True)
    existing = read_split_ids(splits_dir)
    manifest_path = splits_dir / MANIFEST_NAME

    if existing is not None and not rewrite:
        differences = {
            s: {"only_committed": len(existing[s] - ids[s]), "only_regenerated": len(ids[s] - existing[s])}
            for s in SPLIT_NAMES
            if existing[s] != ids[s]
        }
        if differences:
            raise ValueError(
                f"Regenerated split differs from the committed split in {splits_dir}: {differences}. "
                "Check the data version, seed and code. To change the split on purpose, rerun with "
                "--rewrite-splits and tell the team."
            )
        if manifest_path.exists():
            with open(manifest_path, encoding="utf-8") as f:
                committed = json.load(f)
            for field in ("seed", "validation_size"):
                if committed.get(field) != manifest[field]:
                    raise ValueError(
                        f"{MANIFEST_NAME} has {field}={committed.get(field)!r} but the config gives {manifest[field]!r}"
                    )
            return "verified"

    for split in SPLIT_NAMES:
        (splits_dir / f"{split}_question_ids.txt").write_text("\n".join(sorted(ids[split])) + "\n", encoding="utf-8")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    if existing is None:
        return "created"
    return "rewritten" if rewrite else "verified"


# --------------------------------------------------------------------------- saving + loading


def save_outputs(combined: pd.DataFrame, audit: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    combined.to_csv(PREPARED_PATH, sep="\t", index=False, encoding="utf-8")

    # Gold TSV for the internal validation set, in the official scorer's exact column order.
    val = combined[combined["split"] == "val"]
    val[TSV_COLUMNS].to_csv(PROCESSED_DIR / "val_reference.tsv", sep="\t", index=False, encoding="utf-8")

    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_prepared(split: str | None = None) -> pd.DataFrame:
    """Shared loader for all notebooks. `split` is None (all), "train", "val" or "dev"."""
    df = pd.read_csv(PREPARED_PATH, sep="\t", dtype=str, keep_default_na=False)
    for col in ["label", "span_start", "span_end"]:
        df[col] = df[col].astype(int)
    if split is not None:
        if split not in {"train", "val", "dev"}:
            raise ValueError("split must be None, 'train', 'val' or 'dev'")
        df = df[df["split"] == split].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the Task 4 data (join, audit, context, splits).")
    parser.add_argument(
        "--rewrite-splits",
        action="store_true",
        help="Deliberately overwrite the committed split files in data/splits/ (tell the team if you do this).",
    )
    args = parser.parse_args()

    config = load_config()
    seed = config["seed"]
    val_size = config["split"]["validation_size"]
    before = config["context"]["window_chars_before"]
    after = config["context"]["window_chars_after"]

    train_jsonl, dev_jsonl, gold_train, gold_dev = load_raw()

    audit = {
        "upstream_commit": config["data"].get("upstream_commit"),
        "tsv": {
            "train": audit_tsv(gold_train, "train_task_4.tsv"),
            "dev": audit_tsv(gold_dev, "dev_task_4.tsv", reserved=True),
        },
        "jsonl": {"train_responses": len(train_jsonl), "dev_responses": len(dev_jsonl)},
    }

    train_joined, audit["join_train"] = join_and_extract(gold_train, train_jsonl, before, after)
    dev_joined, audit["join_dev"] = join_and_extract(gold_dev, dev_jsonl, before, after)
    audit["join_dev"].pop("label_counts")  # keep reserved dev labels out of the shared audit

    # Same question text under different IDs across train/dev would be hidden leakage.
    train_text = train_joined.groupby(train_joined["question"].map(normalize_question))["question_id"].agg(set)
    dev_text = dev_joined.groupby(dev_joined["question"].map(normalize_question))["question_id"].agg(set)
    common = train_text.index.intersection(dev_text.index)
    audit["question_text_overlap"] = {
        "identical_text_in_train_and_dev": len(common),
        "identical_text_different_ids": int(sum(train_text[t] != dev_text[t] for t in common)),
    }

    combined, split_info, ids = make_splits(train_joined, dev_joined, seed, val_size)
    audit["splits"] = split_info

    expected = {"train_rows": 6231, "dev_rows": 282, "shared_questions": 109, "excluded_rows": 1274, "retained_rows": 4957}
    actual = {
        "train_rows": audit["tsv"]["train"]["rows"],
        "dev_rows": audit["tsv"]["dev"]["rows"],
        "shared_questions": split_info["shared_train_dev_questions"],
        "excluded_rows": split_info["excluded_train_rows"],
        "retained_rows": split_info["retained_pool_rows"],
    }
    audit["expected_vs_actual"] = {k: {"expected": expected[k], "actual": actual[k], "ok": expected[k] == actual[k]} for k in expected}

    # Check the split against the committed manifests BEFORE writing any output.
    split_status = check_or_write_splits(ids, build_manifest(seed, val_size, split_info), SPLITS_DIR, args.rewrite_splits)
    save_outputs(combined, audit)

    print("Audit vs plan:")
    for k, v in audit["expected_vs_actual"].items():
        print(f"  {k:18} expected {v['expected']:>5}  actual {v['actual']:>5}  {'OK' if v['ok'] else 'DIFFERENT - record why'}")
    print("Split rows:", {s: p["rows"] for s, p in split_info["partitions"].items()})
    print("Split questions:", {s: p["questions"] for s, p in split_info["partitions"].items()})
    print(f"span_text differs from answer (corrected citations): train {audit['join_train']['span_text_differs_from_answer']}, dev {audit['join_dev']['span_text_differs_from_answer']}")
    print(f"Split files in data/splits/: {split_status}")
    print(f"Wrote {PREPARED_PATH.relative_to(ROOT)}, {AUDIT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
