import pytest

pytest.importorskip("flask")

from demo import app as demo_app
from demo.predictor import find_citation, make_row
from src.phase2_preprocessing import preprocess_phase2
from src.preprocessing import preprocess_dataframe


def test_citation_is_found_without_diacritics():
    answer = "قال تعالى: ﴿إِنَّ اللَّهَ مَعَ الصَّابِرِينَ﴾ صدق الله"
    start, end = find_citation(answer, "ان الله مع الصابرين".replace("ان", "إن"))
    assert answer[start:end] == "إِنَّ اللَّهَ مَعَ الصَّابِرِينَ"


@pytest.mark.parametrize("answer,status,context", [
    ("قبل الشاهد بعد", "found", "قبل بعد"),
    ("نص اخر", "not_found", "نص اخر"),
    ("", "empty", ""),
])
def test_context_reaches_both_cleaners(answer, status, context):
    row, found = make_row("سؤال", "الشاهد", "matn", answer)
    assert found == status
    assert preprocess_dataframe(row).cleaned_context.iloc[0] == context
    assert preprocess_phase2(row, "P1").cleaned_context.iloc[0].split() == context.split()


def test_context_window_is_300_characters_each_side():
    row, _ = make_row("سؤال", "الشاهد", "Ayah", "ا" * 500 + "الشاهد" + "ب" * 500)
    assert (len(row.context_before[0]), len(row.context_after[0])) == (300, 300)


def test_exact_position_wins_over_search():
    row, status = make_row("سؤال", "الشاهد", "matn", "الشاهد ثم الشاهد", (10, 16))
    assert status == "found" and row.context_before[0] == "الشاهد ثم "


VALID = {"question": "سؤال", "citation": "آية", "type": "Ayah", "answer": "", "models": ["lr"]}


@pytest.mark.parametrize("change", [
    {"question": " "}, {"citation": "َ"}, {"type": "x"}, {"models": []}, {"models": ["x"]},
    {"models": [[]]}, {"question": 3}, {"answer": "ا" * 20001},
    {"place": [0, 5]}, {"place": "x"},
])
def test_bad_input_is_rejected(change):
    assert demo_app.app.test_client().post("/api/predict", json={**VALID, **change}).status_code == 400


def test_missing_checkpoint_never_gives_a_prediction(monkeypatch):
    monkeypatch.setattr(demo_app, "unavailable_reason", lambda key: "missing")
    monkeypatch.setattr(demo_app.predictor, "predict", lambda *_: pytest.fail("must not run"))
    result = demo_app.app.test_client().post("/api/predict", json=VALID).get_json()["results"][0]
    assert result["error"] == "missing" and "label" not in result


def test_model_list_shows_recorded_scores():
    models = {m["id"]: m for m in demo_app.app.test_client().get("/api/models").get_json()}
    assert len(models) == 9
    assert round(models["arabert"]["development"], 3) == 0.663
    assert models["semantic_lr"]["development"] is None
