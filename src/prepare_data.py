"""Load, join, audit and split the IslamicEval 2026 Task 4 data."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def load_raw():
    """Read the four raw Task 4 files from data/raw/ without changing ID types."""
    train = pd.read_json(RAW_DIR / "train.jsonl", lines=True, dtype=False)
    dev = pd.read_json(RAW_DIR / "dev.jsonl", lines=True, dtype=False)
    gold_train = pd.read_csv(RAW_DIR / "train_task_4.tsv", sep="\t", dtype=str, keep_default_na=False)
    gold_dev = pd.read_csv(RAW_DIR / "dev_task_4.tsv", sep="\t", dtype=str, keep_default_na=False)
    return train, dev, gold_train, gold_dev


if __name__ == "__main__":
    train, dev, gold_train, gold_dev = load_raw()
    print("train.jsonl:", train.shape, "| dev.jsonl:", dev.shape)
    print("train_task_4.tsv:", gold_train.shape, "| dev_task_4.tsv:", gold_dev.shape)
    print(gold_train.columns.tolist())
