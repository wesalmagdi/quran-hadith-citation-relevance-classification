const $ = id => document.getElementById(id);
const fields = ["question", "citation", "answer"];
// The loaded dataset row, until the user edits any text.
let loaded = null;

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showError(text) {
  $("message").textContent = text;
  $("message").hidden = !text;
}

async function api(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Cannot reach the demo server. Check that it is still running.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "The server could not complete the request.");
  return data;
}

const percent = value => value === null ? "not run" : (100 * value).toFixed(1);

async function loadModels() {
  const list = await api("/api/models");
  const box = $("models");
  box.replaceChildren();
  let group = "";
  for (const model of list) {
    if (model.group !== group) box.append(make("h3", group = model.group));
    const label = make("label", undefined, model.unavailable ? "model off" : "model");
    const input = make("input");
    input.type = "checkbox";
    input.value = model.id;
    input.disabled = Boolean(model.unavailable);
    input.checked = model.id === "lr";
    label.append(input, make("b", model.name),
      make("span", `Val ${percent(model.validation)} · Dev ${percent(model.development)}`, "scores"),
      make("small", model.description));
    if (model.unavailable) label.append(make("small", model.unavailable, "off-note"));
    box.append(label);
  }
}

// Old results must not stay next to text or models that have changed.
function stale() {
  $("output").hidden = true;
}

function setAll(on) {
  document.querySelectorAll("#models input:not(:disabled)").forEach(box => { box.checked = on; });
  stale();
}

function render(data) {
  const done = data.results.filter(result => !result.error);
  const yes = done.filter(result => result.label === 1).length;
  $("summary").textContent = !done.length ? "No model could run."
    : done.length === 1 ? `${done[0].name}: ${yes ? "relevant" : "not relevant"}`
    : `${yes} of ${done.length} models say relevant`;
  $("context").textContent = {
    found: "The words around the citation were used as context.",
    not_found: "The citation was not found in the text. The first 600 characters were used as context.",
    empty: "No surrounding text was given. The models were trained with context, so results may be weaker.",
  }[data.context];
  $("truth").hidden = loaded === null;
  $("truth").textContent = loaded ? `Dataset label: ${loaded.label === 1 ? "relevant" : "not relevant"}` : "";
  $("results").replaceChildren(...data.results.map(result => {
    const item = make("li");
    item.append(make("b", result.name));
    if (result.error) {
      item.append(make("p", result.error, "failed"));
      return item;
    }
    item.append(make("p", result.label ? "✓ Relevant" : "✗ Not relevant", `verdict ${result.label ? "yes" : "no"}`));
    item.append(make("p", result.score !== undefined
      ? `Score for relevant: ${result.score.toFixed(3)}`
      : `Distance from the boundary: ${result.margin.toFixed(3)}`));
    item.append(make("small", `${result.seconds.toFixed(2)} s`));
    return item;
  }));
  $("output").hidden = false;
  $("output").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

$("form").addEventListener("input", () => { loaded = null; stale(); });
$("models").addEventListener("input", event => { event.stopPropagation(); stale(); });
$("all").addEventListener("click", () => setAll(true));
$("none").addEventListener("click", () => setAll(false));
$("clear").addEventListener("click", () => {
  fields.forEach(id => { $(id).value = ""; });
  loaded = null;
  showError("");
  stale();
  $("question").focus();
});
$("example").addEventListener("click", async () => {
  showError("");
  try {
    const row = await api("/api/example");
    fields.forEach(id => { $(id).value = row[id]; });
    document.querySelector(`input[name=type][value=${row.type}]`).checked = true;
    loaded = row;
    stale();
  } catch (error) { showError(error.message); }
});
$("form").addEventListener("submit", async event => {
  event.preventDefault();
  showError("");
  stale();
  const body = { type: document.querySelector("input[name=type]:checked").value,
    models: [...document.querySelectorAll("#models input:checked")].map(box => box.value) };
  // Text boxes change line breaks, so an unedited example is sent as it was stored.
  fields.forEach(id => { body[id] = loaded ? loaded[id] : $(id).value; });
  if (loaded) body.place = loaded.place;
  const controls = [...document.querySelectorAll("button, textarea, input")].filter(node => !node.disabled);
  controls.forEach(node => { node.disabled = true; });
  $("submit").textContent = "Checking… the first E5 run takes longer";
  try {
    render(await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }));
  } catch (error) { showError(error.message); }
  controls.forEach(node => { node.disabled = false; });
  $("submit").textContent = "Check relevance";
});
loadModels().catch(error => { $("models").replaceChildren(); showError(error.message); });
