"""Local website for trying the citation relevance models. Run: python -m demo.app"""

import argparse
from time import perf_counter

from flask import Flask, jsonify, render_template, request

from demo.predictor import Predictor, make_row
from demo.registry import CATALOG, recorded_scores, unavailable_reason
from src.preprocessing import clean_arabic

LIMITS = {"question": 2000, "citation": 6000, "answer": 20000}

app = Flask(__name__)
app.json.ensure_ascii = False
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
predictor = Predictor()


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/models")
def models():
    scores = recorded_scores()
    result = []
    for key, name, group, description in CATALOG:
        result.append({"id": key, "name": name, "group": group, "description": description,
                       "unavailable": unavailable_reason(key), **scores[key]})
    return jsonify(result)


@app.get("/api/example")
def example():
    """A random development citation. The models were not trained on these questions."""
    from src.prepare_data import load_prepared
    try:
        row = load_prepared("dev").sample(1).iloc[0]
    except (OSError, SystemExit):
        return jsonify(error="The dataset is not prepared on this computer. See the README."), 404
    return jsonify(question=row.question, citation=row.span_text, type=row.span_type,
                   answer=row.generated_answer, label=int(row.label),
                   place=[int(row.span_start), int(row.span_end)])


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send the text as JSON."), 400
    text = {name: data.get(name, "") for name in LIMITS}
    for name, value in text.items():
        if not isinstance(value, str):
            return jsonify(error=f"The {name} must be text."), 400
        if len(value) > LIMITS[name]:
            return jsonify(error=f"The {name} is too long. The limit is {LIMITS[name]:,} characters."), 400
    for name in ("question", "citation"):
        if not clean_arabic(text[name]):
            return jsonify(error=f"Write the {name} first."), 400
    if data.get("type") not in ("Ayah", "matn"):
        return jsonify(error="Choose Quran verse or Hadith."), 400
    names = {key: name for key, name, _, _ in CATALOG}
    chosen = data.get("models")
    if not isinstance(chosen, list) or not chosen or any(not isinstance(k, str) or k not in names for k in chosen):
        return jsonify(error="Choose at least one model."), 400

    place = data.get("place")
    if place is not None and not (isinstance(place, list) and len(place) == 2 and all(type(i) is int for i in place)
                                  and 0 <= place[0] < place[1] <= len(text["answer"])):
        return jsonify(error="The citation position is not valid."), 400
    row, context = make_row(text["question"], text["citation"], data["type"], text["answer"], place)
    results = []
    for key in dict.fromkeys(chosen):
        entry = {"id": key, "name": names[key]}
        reason = unavailable_reason(key)
        if reason:
            entry["error"] = reason
        else:
            start = perf_counter()
            try:
                entry.update(predictor.predict(key, row))
            except Exception:
                app.logger.exception("Model %s failed", key)
                entry["error"] = "This model could not run. See the terminal for details."
            entry["seconds"] = perf_counter() - start
        results.append(entry)
    return jsonify(context=context, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    # Local only: this is Flask's development server.
    app.run(host="127.0.0.1", port=parser.parse_args().port, threaded=True)
