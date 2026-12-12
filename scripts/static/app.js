const state = { meta: null, busy: false, revision: 0, controller: null, metadataController: null, example: false };
const grid = document.getElementById("featureGrid");
const form = document.getElementById("predictForm");
const statusEl = document.getElementById("status");
const resultCard = document.getElementById("resultCard");
const eligibilityConfirm = document.getElementById("eligibilityConfirm");
const syntheticMode = new URLSearchParams(window.location.search).get("demo") === "1";
const EXPECTED_MODEL = "compact-37cc11d6f734";
const EXPECTED_SHA = "37cc11d6f73422853fa796b77da7318a22b4e4e77874427c661a5381bc723b73";
const INPUT_ORDER = ["bicarbonate", "index_fibrinogen", "invasive_ventilation", "chloride", "albumin", "sodium", "ptt", "spo2", "bilirubin", "bun", "lactate", "creatinine", "heart_rate"];
const GROUPS = [
  {title: "Index measurement and ventilation", note: "Use the first qualifying fibrinogen measurement and the support active at that time.", names: ["index_fibrinogen", "invasive_ventilation"]},
  {title: "Physiology and acid–base measurements", note: "Use the observation window shown under each field.", names: ["spo2", "heart_rate", "bicarbonate", "lactate"]},
  {title: "Laboratory profile", note: "The latest valid hospital-bounded value before the index measurement.", names: ["sodium", "chloride", "bun", "creatinine", "albumin", "bilirubin", "ptt"]}
];

function setStatus(text, error = false) {
  statusEl.textContent = text;
  statusEl.className = error ? "status error" : "status";
}

function setReady(ready) {
  document.getElementById("predictBtn").disabled = !ready;
  document.getElementById("demoBtn").disabled = !ready;
}

function updateProgress() {
  if (!state.meta) return;
  const supplied = state.meta.features.filter(item => {
    const input = form.elements[item.feature];
    return !input.disabled && input.value.trim() !== "";
  }).length;
  document.getElementById("inputProgress").style.width = `${100 * supplied / 13}%`;
  document.getElementById("inputSummary").textContent = `${supplied} of 13 values provided · ${13 - supplied} not recorded`;
}

function invalidate(message = "Inputs changed. Recalculate to update the estimate.") {
  state.revision += 1;
  if (state.controller) state.controller.abort();
  state.controller = null;
  state.busy = false;
  resultCard.hidden = true;
  document.getElementById("explanationCard").hidden = true;
  document.getElementById("resultPlaceholder").hidden = false;
  setReady(Boolean(state.meta));
  setStatus(message);
  updateProgress();
}

function fmt(value, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, {maximumFractionDigits: digits});
}

function finiteBound(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function validateFeatureInput(item, input) {
  input.setCustomValidity("");
  if (input.value.trim() === "") return;
  const value = Number(input.value);
  if (!Number.isFinite(value)) {
    input.setCustomValidity("Enter a finite numeric value.");
  } else if (item.minimum_exclusive && finiteBound(item.minimum) && value <= item.minimum) {
    input.setCustomValidity(`${item.display_name} must be strictly greater than ${item.minimum} ${item.unit || ""}.`);
  } else if (item.maximum_exclusive && finiteBound(item.maximum) && value >= item.maximum) {
    input.setCustomValidity(`${item.display_name} must be strictly less than ${item.maximum} ${item.unit || ""}.`);
  }
}

function buildField(item) {
    const field = document.createElement("div");
    field.className = item.required ? "field isRequired" : "field";
    const label = document.createElement("div");
    label.className = "labelRow";
    const name = document.createElement("label");
    name.htmlFor = `value-${item.feature}`;
    name.textContent = item.display_name;
    label.appendChild(name);
    if (item.unit) {
      const unit = document.createElement("span");
      unit.className = "unit";
      unit.textContent = item.unit;
      label.appendChild(unit);
    }
    field.appendChild(label);
    const input = document.createElement(item.binary ? "select" : "input");
    input.name = item.feature;
    input.id = `value-${item.feature}`;
    input.className = "inputControl";
    input.required = item.required === true || item.binary === true;
    if (item.binary) {
      [["", "Choose 0 or 1"], ["1", "1 — Active"],
        ["0", "0 — No active support"]].forEach(([value, text]) => {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = text;
        input.appendChild(option);
      });
    } else {
      input.type = "number";
      input.step = "any";
      input.placeholder = input.required ? "Enter value" : "Value or leave blank";
      input.inputMode = "decimal";
      if (finiteBound(item.minimum)) input.min = String(item.minimum);
      if (finiteBound(item.maximum)) input.max = String(item.maximum);
    }
    input.value = "";
    field.appendChild(input);
    if (input.required) {
      const requiredNote = document.createElement("div");
      requiredNote.className = "requiredNote";
      requiredNote.textContent = "Required";
      field.appendChild(requiredNote);
    } else {
      const missing = document.createElement("label");
      missing.className = "missingToggle";
      const toggle = document.createElement("input");
      toggle.type = "checkbox";
      toggle.id = `missing-${item.feature}`;
      toggle.name = `missing-${item.feature}`;
      const missingText = document.createElement("span");
      missingText.textContent = "Not recorded";
      missing.appendChild(toggle);
      missing.appendChild(missingText);
      toggle.addEventListener("change", () => {
        input.disabled = toggle.checked;
        if (toggle.checked) input.value = "";
        input.setCustomValidity("");
        state.example = false;
        document.getElementById("demoBanner").hidden = true;
        invalidate();
      });
      field.appendChild(missing);
    }
    const helpDetails = document.createElement("details");
    helpDetails.className = "fieldHelp";
    const summary = document.createElement("summary");
    summary.textContent = "Timing & definition";
    helpDetails.appendChild(summary);
    const range = document.createElement("p");
    range.textContent = `Fitting range (1st–99th percentile): ${fmt(item.q01)}–${fmt(item.q99)} ${item.unit || ""}`;
    helpDetails.appendChild(range);
    [["Window", item.window], ["Summary", item.aggregation], ["Missingness", item.missingness]].forEach(([title, text]) => {
      if (!text) return;
      const help = document.createElement("p");
      help.textContent = `${title}: ${text}`;
      helpDetails.appendChild(help);
    });
    field.appendChild(helpDetails);
    return field;
}

function buildInputs(meta) {
  grid.innerHTML = "";
  GROUPS.forEach((group, index) => {
    const section = document.createElement("fieldset");
    section.className = "fieldGroup";
    const legend = document.createElement("legend");
    legend.className = "groupTitle";
    const number = document.createElement("span");
    number.className = "groupNumber";
    number.textContent = String(index + 1).padStart(2, "0");
    const title = document.createElement("span");
    title.textContent = group.title;
    legend.appendChild(number);
    legend.appendChild(title);
    section.appendChild(legend);
    const note = document.createElement("p");
    note.className = "groupDescription";
    note.textContent = group.note;
    section.appendChild(note);
    const fields = document.createElement("div");
    fields.className = "groupFields";
    group.names.forEach(feature => fields.appendChild(buildField(meta.features.find(item => item.feature === feature))));
    section.appendChild(fields);
    grid.appendChild(section);
  });
  updateProgress();
}

function payloadFromForm() {
  const payload = {};
  state.meta.features.forEach((item) => {
    const input = form.elements[item.feature];
    const raw = input.value.trim();
    if (raw === "" || input.disabled) {
      if (input.required) throw new Error(`${item.display_name} requires an explicit entry.`);
      payload[item.feature] = null;
    } else {
      const numeric = Number(raw);
      if (!Number.isFinite(numeric)) throw new Error(`${item.display_name} requires a finite numeric value.`);
      payload[item.feature] = numeric;
    }
  });
  return payload;
}

function drawShap(rows, baseValue, probability) {
  const plot = document.getElementById("shapPlot");
  plot.innerHTML = "";
  const top = rows.map((row) => ({...row}));
  let running = baseValue;
  const steps = top.map((row) => {
    const start = running;
    const end = start + row.shap;
    running = end;
    return {...row, start, end};
  });
  const domainValues = [0, 1, baseValue, probability, ...steps.flatMap((row) => [row.start, row.end])];
  const domainMin = Math.min(...domainValues);
  const domainMax = Math.max(...domainValues);
  const span = Math.max(domainMax - domainMin, 0.001);
  const pct = (value) => 100 * (value - domainMin) / span;
  document.getElementById("waterfallMeta").innerHTML = `
    <span><b>Median-reference prediction<br>(local baseline)</b> ${fmt(100 * baseValue, 1)}%</span>
    <span><b>f(x)</b> ${fmt(100 * probability, 1)}%</span>`;
  steps.forEach((row, index) => {
    const line = document.createElement("div");
    line.className = "shapRow";
    const left = pct(Math.min(row.start, row.end));
    const width = Math.max(pct(Math.max(row.start, row.end)) - left, 0.35);
    const end = pct(row.end);
    const base = pct(baseValue);
    const finalValue = pct(probability);
    const colour = row.shap < 0 ? "#2C7BB6" : "#D7191C";
    const valueLabel = row.is_remainder
      ? '<span class="aggregateLabel">Aggregated contribution</span>'
      : row.value === null || row.imputed === true
        ? '<span class="missingLabel">Missing (frozen imputation)</span>'
        : `<span>${fmt(row.value)} ${row.unit || ""}</span>`;
    line.innerHTML = `
      <div class="shapLabel"><strong>${row.display_name}</strong>${valueLabel}</div>
      <div class="shapTrack" style="--base:${base}%;--final:${finalValue}%">
        <i style="left:${left}%;width:${width}%;background:${colour}"></i>
        ${index < steps.length - 1 ? `<b style="left:${end}%"></b>` : ""}
      </div>
      <div class="shapValue ${row.shap < 0 ? "negative" : "positive"}">${row.shap >= 0 ? "+" : ""}${row.shap.toFixed(3)}</div>`;
    plot.appendChild(line);
  });
}

async function loadMeta() {
  if (state.metadataController) state.metadataController.abort();
  const active = new AbortController();
  state.metadataController = active;
  setReady(false);
  document.getElementById("retryBtn").hidden = true;
  setStatus("Loading model definitions…");
  const timeout = window.setTimeout(() => active.abort(), 15000);
  let metadata;
  try {
    const metaResponse = await fetch("api/meta", {cache: "no-store", signal: active.signal});
    if (!metaResponse.ok) throw new Error("The calculator is temporarily unavailable. Retry model loading.");
    metadata = await metaResponse.json();
    if (metadata.model_version !== EXPECTED_MODEL || metadata.model_sha256 !== EXPECTED_SHA
      || JSON.stringify(metadata.features?.map(item => item.feature)) !== JSON.stringify(INPUT_ORDER)) {
      throw new Error("Model definitions do not match this calculator. Reload the page.");
    }
  } catch (error) {
    if (state.metadataController === active) {
      state.meta = null;
      document.getElementById("retryBtn").hidden = false;
      setStatus(error.name === "AbortError" ? "Model loading timed out. Retry model loading." : error.message, true);
    }
    return;
  } finally {
    window.clearTimeout(timeout);
  }
  if (state.metadataController !== active) return;
  state.metadataController = null;
  state.meta = metadata;
  document.getElementById("population").textContent = state.meta.intended_population;
  document.getElementById("timeZero").textContent = state.meta.time_zero;
  document.getElementById("modelBadge").textContent = `${state.meta.model_version} · frozen ensemble`;
  document.getElementById("identityNote").textContent = `GBM + random forest + ridge · SHA-256 ${state.meta.model_sha256}`;
  document.getElementById("privacyNote").textContent = state.meta.privacy;
  document.getElementById("explainNote").textContent = state.meta.explanation;
  document.getElementById("featurePolicy").textContent = state.meta.feature_policy || "Use the source-specific observation windows and missingness rules shown with each input.";
  buildInputs(state.meta);
  setReady(true);
  setStatus("Enter values or load the synthetic example.");
  if (syntheticMode) {
    loadExample();
    state.demoTimer = window.setTimeout(() => form.requestSubmit(), 250);
  }
}

function loadExample() {
  if (!state.meta) return;
  resetInputs();
  const example = {bicarbonate: 15, index_fibrinogen: 80, invasive_ventilation: 1,
    chloride: 112, albumin: 2.2, sodium: 145, ptt: 60, spo2: 92,
    bilirubin: 5, bun: 45, lactate: 5, creatinine: 2, heart_rate: 115};
  Object.entries(example).forEach(([feature, value]) => { form.elements[feature].value = value; });
  eligibilityConfirm.checked = true;
  state.example = true;
  document.getElementById("demoBanner").hidden = false;
  updateProgress();
  setStatus("Synthetic example loaded — fabricated values, not a patient record.");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.busy || !state.meta) return;
  state.meta.features.forEach((item) => validateFeatureInput(item, form.elements[item.feature]));
  if (!form.reportValidity()) return;
  const revision = state.revision;
  const active = new AbortController();
  state.controller = active;
  state.busy = true;
  resultCard.hidden = true;
  document.getElementById("explanationCard").hidden = true;
  setStatus("Calculating…");
  const submitButton = form.querySelector('button[type="submit"]');
  submitButton.disabled = true;
  const timeout = window.setTimeout(() => active.abort(), 90000);
  try {
    const submittedInputs = JSON.stringify(payloadFromForm());
    const response = await fetch("api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: submittedInputs,
      signal: active.signal,
      cache: "no-store"
    });
    const data = await response.json();
    if (revision !== state.revision) return;
    if (!response.ok || !data.ok) throw new Error(data.error || "Prediction failed");
    if (data.model_version !== state.meta.model_version || data.model_sha256 !== state.meta.model_sha256) throw new Error("Model version changed; reload the page before calculating again");
    if (!Number.isFinite(data.probability) || data.probability < 0 || data.probability > 1 || !Number.isFinite(data.percent)
      || Math.abs(data.percent - 100 * data.probability) > 1e-8 || !Number.isFinite(data.threshold)
      || data.threshold !== state.meta.threshold || !Array.isArray(data.local_shap) || data.local_shap.length !== 13
      || data.local_shap.some(row => !Number.isFinite(row.shap)) || !Number.isFinite(data.base_value)
      || Math.abs(data.base_value + data.local_shap.reduce((sum, row) => sum + row.shap, 0) - data.probability) > 1e-8) {
      throw new Error("The calculator returned an incomplete result. Please try again.");
    }
    if (submittedInputs !== JSON.stringify(payloadFromForm()) || !eligibilityConfirm.checked) throw new Error("Inputs or eligibility confirmation changed during calculation; verify and recalculate");
    document.getElementById("riskValue").textContent = `${data.percent.toFixed(1)}%`;
    document.getElementById("riskMeter").style.width = `${Math.min(data.percent, 100)}%`;
    document.getElementById("riskClass").textContent = `${data.classification} (${(100 * data.threshold).toFixed(1)}% locked threshold)`;
    document.getElementById("warningBox").textContent = data.warnings.join(" ");
    const missing = data.missing_features.length;
    document.getElementById("resultInputSummary").textContent = missing
      ? `${13 - missing} measured values · ${missing} missing measurements handled by frozen imputation.`
      : "All 13 predictor values provided.";
    drawShap(data.local_shap, data.base_value, data.probability);
    resultCard.hidden = false;
    document.getElementById("resultPlaceholder").hidden = true;
    document.getElementById("explanationCard").hidden = false;
    resultCard.scrollIntoView({behavior: "smooth", block: "start"});
    setStatus(state.example ? "Synthetic example completed." : "Estimate calculated.");
  } catch (error) {
    if (revision !== state.revision) return;
    setStatus(error.name === "AbortError" ? "The calculation timed out. Please try again." : error.message, true);
  } finally {
    window.clearTimeout(timeout);
    if (state.controller === active) {
      submitButton.disabled = false;
      state.busy = false;
      state.controller = null;
    }
  }
});

form.addEventListener("input", (event) => {
  const item = state.meta?.features.find((feature) => feature.feature === event.target.name);
  if (item) validateFeatureInput(item, event.target);
  state.example = false;
  document.getElementById("demoBanner").hidden = true;
  invalidate();
});

form.addEventListener("change", (event) => {
  const item = state.meta?.features.find((feature) => feature.feature === event.target.name);
  if (item) {
    validateFeatureInput(item, event.target);
    event.target.reportValidity();
  }
});

function resetInputs() {
  window.clearTimeout(state.demoTimer);
  invalidate("");
  if (state.meta) buildInputs(state.meta);
  eligibilityConfirm.checked = false;
  state.example = false;
  document.getElementById("demoBanner").hidden = true;
}

document.getElementById("resetBtn").addEventListener("click", resetInputs);
document.getElementById("demoBtn").addEventListener("click", loadExample);
document.getElementById("retryBtn").addEventListener("click", loadMeta);

loadMeta().catch(error => setStatus("Could not load the calculator. Please retry.", true));
