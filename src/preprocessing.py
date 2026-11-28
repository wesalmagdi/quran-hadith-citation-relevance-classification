"""Shared Arabic text preprocessing for IslamicEval Task 4."""
import pandas as pd
import re
import unicodedata


## what to transform!!


# Ordinary Arabic diacritics
ARABIC_DIACRITICS = {
    chr(codepoint)
    for codepoint in range(0x064B, 0x0653)
}

QURANIC_MARKS = {
    "\u0657",
    "\u065E",
    "\u0670",
    "\u06D6",
    "\u06D7",
    "\u06D8",
    "\u06D9",
    "\u06DA",
    "\u06DB",
    "\u06DF",
    "\u06E1",
    "\u06E2",
    "\u06E5",
}
TATWEEL = "\u0640"

STRUCTURAL_MARKS = {
    "\u06DD",  # End of Ayah
    "\u06DE",  # Rub el Hizb
    "\u2B50",  # Decorative star
}
DIRECTION_MARKS = {
    "\u061C",
    "\u200E",
    "\u200F",
}


##the extra alef normalization
ALEF_MAP = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
})

TEXT_COLUMNS = {
    "question": "cleaned_question",
    "span_text": "cleaned_citation",
    "context": "cleaned_context",
}

ANNOTATION_PATTERN = re.compile(
    r"<(?:aya_start|aya_end|hadith_start|hadith_end|0x0A)>",
    flags=re.IGNORECASE
)


REMOVE_CHARS = (
    ARABIC_DIACRITICS
    | QURANIC_MARKS
    | DIRECTION_MARKS
    | {TATWEEL}
)

CLEANING_TABLE = {
    ord(char): None
    for char in REMOVE_CHARS
}

CLEANING_TABLE.update({
    ord(char): " "
    for char in STRUCTURAL_MARKS
})


## transofrmation functions!!


def clean_arabic(
    text: str,
    normalize_alef: bool = False
) -> str:
    """Clean Arabic text for citation relevance classification."""

    if not isinstance(text, str):
        raise TypeError("Expected a string")

    # 1. Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Replace encoded line breaks
    text = re.sub(
        r"_x000[DA]_",
        " ",
        text,
        flags=re.IGNORECASE
    )
    text = ANNOTATION_PATTERN.sub(" ", text)
    # 3. Remove or replace selected characters
    text = text.translate(CLEANING_TABLE)

    # 4. Normalize Unicode again after removal
    text = unicodedata.normalize("NFC", text)

    # 5. Optional Alef normalization
    if normalize_alef:
        text = text.translate(ALEF_MAP)

    # 6. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text



## 3. Tokenization functions!!

def tokenize_arabic(text: str) -> list[str]:
    """Tokenize cleaned text while preserving letters,
    combining marks, numbers and short words."""

    if not isinstance(text, str):
        raise TypeError("Expected a string")

    tokens = []
    current = []

    for char in text:
        category = unicodedata.category(char)

        if category.startswith(("L", "N")):
            current.append(char)

        elif category.startswith("M") and current:
            current.append(char)

        else:
            if current:
                tokens.append("".join(current))
                current = []

    if current:
        tokens.append("".join(current))

    return tokens

def preprocess_dataframe(
    df: pd.DataFrame,
    normalize_alef: bool = False
) -> pd.DataFrame:
    """Clean question, citation and context columns.

    Preserve original text, identifiers, labels,
    offsets and row ordering.

    Return a new DataFrame without modifying the input.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")

    missing_columns = [
        column
        for column in TEXT_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    result = df.copy()

    for original, cleaned in TEXT_COLUMNS.items():

        result[cleaned] = result[original].map(
            lambda text: clean_arabic(
                text,
                normalize_alef=normalize_alef
            )
        )

    for column in [
        "cleaned_question",
        "cleaned_citation"
    ]:

        if result[column].eq("").any():
            raise ValueError(
                f"Empty required text after cleaning: {column}"
            )

    return result

