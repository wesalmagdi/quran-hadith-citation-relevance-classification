"""Shared Arabic text preprocessing for IslamicEval Task 4."""
import pandas as pd
import re
import unicodedata
import operator


## what to transform!!


# Ordinary Arabic diacritics
ARABIC_DIACRITICS = {
    chr(codepoint)
    for codepoint in range(0x064B, 0x0653)
}

QURANIC_MARKS = {
    "\u0656",  # Arabic Subscript Alef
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

CONTEXT_SOURCE_COLUMNS = {
    "generated_answer", "span_start", "span_end",
    "context_before", "context_after",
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


def _extract_context_without_markers(row):
    """Remove known tags, including window-cut fragments, using raw positions.

    The raw context and offsets stay unchanged. Source positions distinguish
    real tag fragments from ordinary text such as the word 'start'.
    """
    answer = row["generated_answer"]
    before = row["context_before"]
    after = row["context_after"]
    context = row["context"]
    if not all(isinstance(value, str) for value in (answer, before, after, context)):
        raise TypeError("Expected strings in context source fields")

    start = operator.index(row["span_start"])
    end = operator.index(row["span_end"])
    left = start - len(before)
    right = end + len(after)
    if not (0 <= left <= start < end <= right <= len(answer)):
        raise ValueError("Invalid context source offsets")
    if (answer[left:start] != before or answer[end:right] != after
            or context != f"{before} {after}".strip()):
        raise ValueError("Raw context does not match its source offsets")

    markers = list(ANNOTATION_PATTERN.finditer(answer))

    def without_markers(window_start, window_end):
        pieces = []
        cursor = window_start
        for marker in markers:
            if marker.end() <= window_start:
                continue
            if marker.start() >= window_end:
                break
            # Remove only the part of this known tag inside the raw window.
            pieces.extend((answer[cursor:max(window_start, marker.start())], " "))
            cursor = min(window_end, marker.end())
        pieces.append(answer[cursor:window_end])
        return "".join(pieces)

    return f"{without_markers(left, start)} {without_markers(end, right)}"


def _clean_context_from_source(row, normalize_alef):
    """Apply original P0 cleaning to source-aware context."""
    text = _extract_context_without_markers(row)
    return clean_arabic(text, normalize_alef=normalize_alef)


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
    has_context_source = CONTEXT_SOURCE_COLUMNS.issubset(result.columns)

    for original, cleaned in TEXT_COLUMNS.items():
        if original == "context" and has_context_source and not result.empty:
            result[cleaned] = result.apply(
                lambda row: _clean_context_from_source(row, normalize_alef),
                axis=1,
            )
        else:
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

