"""Phase 2 Arabic preprocessing for semantic representations."""

import re
import unicodedata
import pandas as pd

from src.preprocessing import (
    ANNOTATION_PATTERN,
    _extract_context_without_markers,
    DIRECTION_MARKS,
    STRUCTURAL_MARKS,
    TATWEEL,
    TEXT_COLUMNS,
    CONTEXT_SOURCE_COLUMNS,
    preprocess_dataframe,
)

P1_REMOVE_CHARS = DIRECTION_MARKS | {TATWEEL}

P1_CLEANING_TABLE = {
    ord(char): None
    for char in P1_REMOVE_CHARS
}

P1_CLEANING_TABLE.update({
    ord(char): " "
    for char in STRUCTURAL_MARKS
})

def clean_arabic_p1(text: str) -> str:
    """Clean Arabic text while preserving linguistic information."""

    if not isinstance(text, str):
        raise TypeError("Expected a string")

    # 1. Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Remove encoded line breaks and annotation tags
    text = re.sub(
        r"_x000[DA]_",
        " ",
        text,
        flags=re.IGNORECASE
    )

    text = ANNOTATION_PATTERN.sub(" ", text)

    # 3. Remove formatting-only characters
    text = text.translate(P1_CLEANING_TABLE)

    # 4. Restore Unicode consistency
    text = unicodedata.normalize("NFC", text)

    # 5. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text



def _clean_context_p1(row):
    """Remove source-aware tags and preserve linguistic marks."""
    text = _extract_context_without_markers(row)
    return clean_arabic_p1(text)


def preprocess_phase2(
    df: pd.DataFrame,
    variant: str = "P1"
) -> pd.DataFrame:
    """Apply P0 or P1 preprocessing while preserving raw data."""

    if variant not in {"P0", "P1"}:
        raise ValueError("variant must be P0 or P1")

    # Reuse the original Phase 1 pipeline
    if variant == "P0":
        return preprocess_dataframe(
            df,
            normalize_alef=False
        )

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    required = set(TEXT_COLUMNS) | CONTEXT_SOURCE_COLUMNS
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    result = df.copy()

    for original, cleaned in TEXT_COLUMNS.items():
        if original == "context" and not result.empty:
            result[cleaned] = result.apply(
                _clean_context_p1,
                axis=1
            )
        else:
            result[cleaned] = result[original].map(
                clean_arabic_p1
            )

    for column in ["cleaned_question", "cleaned_citation"]:
        if result[column].eq("").any():
            raise ValueError(
                f"Empty required text after cleaning: {column}"
            )

    return result
