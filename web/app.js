"use strict";

const STORAGE_KEY = "complaint-extractor-api-key";

const FIELD_META = [
  ["product_group", "Product group"],
  ["issue", "Issue"],
  ["company", "Company"],
  ["amount_in_dispute", "Amount in dispute"],
  ["contacted_company_first", "Contacted company first"],
  ["requested_resolution", "Requested resolution"],
];

// Synthetic examples for trying the UI; not real complaints.
const SAMPLES = [
  "I was charged an unexpected $350 interest fee by Citi. I contacted the bank and want a refund.",
  "A collection agency keeps calling me about a debt I already paid in full. I sent a debt validation "
    + "letter and they never responded. Please stop calling me and remove this from my credit report.",
  "Someone opened a credit card in my name at Capital One without my permission. I disputed it with "
    + "Equifax but they did not investigate properly. I want this fraudulent account deleted.",
];

const els = {
  status: document.getElementById("service-status"),
  settingsToggle: document.getElementById("settings-toggle"),
  settingsPanel: document.getElementById("settings-panel"),
  apiKey: document.getElementById("api-key"),
  clearKey: document.getElementById("clear-key"),
  authHint: document.getElementById("auth-hint"),
  narrative: document.getElementById("narrative"),
  charCount: document.getElementById("char-count"),
  extractBtn: document.getElementById("extract-btn"),
  sampleBtn: document.getElementById("sample-btn"),
  clearBtn: document.getElementById("clear-btn"),
  fileInput: document.getElementById("file-input"),
  error: document.getElementById("error"),
  emptyState: document.getElementById("empty-state"),
  result: document.getElementById("result"),
  meta: document.getElementById("meta"),
  validBadge: document.getElementById("valid-badge"),
  latency: document.getElementById("latency"),
  fields: document.getElementById("fields"),
  notesWrap: document.getElementById("notes-wrap"),
  notes: document.getElementById("notes"),
  rawJson: document.getElementById("raw-json"),
  copyBtn: document.getElementById("copy-btn"),
  downloadBtn: document.getElementById("download-btn"),
  requestIdLine: document.getElementById("request-id-line"),
  localNote: document.getElementById("local-note"),
  demoNote: document.getElementById("demo-note"),
};

const state = {
  maxChars: 20000,
  sampleIndex: 0,
  lastPayload: null,
  busy: false,
};

function setStatus(kind, text) {
  els.status.textContent = text;
  els.status.className = `pill ${kind}`;
}

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = !message;
}

function updateCharCount() {
  const length = els.narrative.value.length;
  els.charCount.textContent = `${length.toLocaleString()} / ${state.maxChars.toLocaleString()}`;
  els.charCount.className = length > state.maxChars ? "hint pill-bad" : "hint";
}

function loadApiKey() {
  try {
    els.apiKey.value = sessionStorage.getItem(STORAGE_KEY) || "";
  } catch (_err) {
    els.apiKey.value = "";
  }
}

function saveApiKey() {
  try {
    if (els.apiKey.value) {
      sessionStorage.setItem(STORAGE_KEY, els.apiKey.value);
    } else {
      sessionStorage.removeItem(STORAGE_KEY);
    }
  } catch (_err) {
    // sessionStorage can be unavailable in hardened browser modes; the key still works for this page.
  }
}

function setSettingsOpen(open) {
  els.settingsPanel.hidden = !open;
  els.settingsToggle.setAttribute("aria-expanded", String(open));
}

function formatValue(field, value) {
  if (value === null || value === undefined) {
    return { text: "Not stated", isNull: true };
  }
  if (typeof value === "boolean") {
    return { text: value ? "Yes" : "No", isNull: false };
  }
  if (field === "amount_in_dispute" && typeof value === "number") {
    const formatted = value.toLocaleString(undefined, {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 2,
    });
    return { text: formatted, isNull: false };
  }
  const text = String(value)
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
  return { text, isNull: false };
}

function renderResult(payload) {
  state.lastPayload = payload;
  els.emptyState.hidden = true;
  els.result.hidden = false;
  els.meta.hidden = false;

  if (payload.valid) {
    els.validBadge.textContent = "Valid schema";
    els.validBadge.className = "pill pill-ok";
  } else {
    els.validBadge.textContent = "No valid label";
    els.validBadge.className = "pill pill-bad";
  }
  els.latency.textContent = `${Number(payload.latency_ms || 0).toLocaleString()} ms`;

  els.fields.replaceChildren();
  const label = payload.label || {};
  for (const [field, title] of FIELD_META) {
    const value = formatValue(field, label[field]);
    const wrap = document.createElement("div");
    wrap.className = field === "issue" ? "field field-wide" : "field";

    const dt = document.createElement("dt");
    dt.textContent = title;

    const dd = document.createElement("dd");
    dd.textContent = value.text;
    if (value.isNull) {
      dd.className = "is-null";
    }

    wrap.append(dt, dd);
    els.fields.append(wrap);
  }

  const notes = Array.isArray(payload.notes) ? payload.notes : [];
  els.notes.replaceChildren();
  if (notes.length) {
    for (const note of notes) {
      const li = document.createElement("li");
      li.textContent = String(note);
      els.notes.append(li);
    }
    els.notesWrap.hidden = false;
  } else {
    els.notesWrap.hidden = true;
  }

  els.rawJson.textContent = JSON.stringify(payload, null, 2);
  els.requestIdLine.textContent = `Request ID: ${payload.request_id || "not provided"}`;
}

function describeHttpError(status, body) {
  let detail = "";
  if (body) {
    if (typeof body.detail === "string") {
      detail = body.detail;
    } else if (Array.isArray(body.detail)) {
      detail = body.detail.map((item) => item.msg || "").filter(Boolean).join("; ");
    } else if (typeof body.error === "string") {
      detail = body.error;
    }
  }
  if (status === 401) {
    setSettingsOpen(true);
    return "API key missing or invalid. Open API key settings and enter the key configured on the server.";
  }
  if (status === 413) {
    return detail || "The narrative is too long for this server.";
  }
  if (status === 422) {
    return detail ? `Check the narrative: ${detail}` : "The narrative needs at least one non-blank character.";
  }
  if (status === 429) {
    return "Rate limit reached. Wait a moment and try again.";
  }
  if (status === 503) {
    return `The model is not ready yet (${detail || "service unavailable"}). Try again shortly.`;
  }
  return `Request failed (HTTP ${status})${detail ? `: ${detail}` : ""}.`;
}

async function extract() {
  if (state.busy) return;
  const narrative = els.narrative.value.trim();
  showError("");
  if (!narrative) {
    showError("Paste a complaint narrative first.");
    els.narrative.focus();
    return;
  }
  if (narrative.length > state.maxChars) {
    showError(`Narrative exceeds the ${state.maxChars.toLocaleString()} character limit.`);
    return;
  }

  state.busy = true;
  els.extractBtn.disabled = true;
  els.extractBtn.textContent = "Extracting…";

  const headers = { "Content-Type": "application/json" };
  const key = els.apiKey.value.trim();
  if (key) {
    headers["X-API-Key"] = key;
  }

  try {
    const response = await fetch("/api/v1/extract", {
      method: "POST",
      headers,
      body: JSON.stringify({ narrative }),
      cache: "no-store",
    });
    let body = null;
    try {
      body = await response.json();
    } catch (_err) {
      body = null;
    }
    if (!response.ok) {
      showError(describeHttpError(response.status, body));
      return;
    }
    if (!body || typeof body !== "object") {
      showError("The server returned an unexpected response.");
      return;
    }
    renderResult(body);
  } catch (_err) {
    showError("Could not reach the service. Check that it is running and try again.");
  } finally {
    state.busy = false;
    els.extractBtn.disabled = false;
    els.extractBtn.textContent = "Extract fields";
  }
}

async function copyJson() {
  if (!state.lastPayload) return;
  const text = JSON.stringify(state.lastPayload, null, 2);
  const original = els.copyBtn.textContent;
  try {
    if (navigator.clipboard && globalThis.isSecureContext) {
      await navigator.clipboard.writeText(text);
    } else {
      const helper = document.createElement("textarea");
      helper.value = text;
      helper.setAttribute("readonly", "");
      helper.className = "sr-only";
      document.body.append(helper);
      helper.select();
      document.execCommand("copy");
      helper.remove();
    }
    els.copyBtn.textContent = "Copied";
  } catch (_err) {
    els.copyBtn.textContent = "Copy failed";
  }
  setTimeout(() => {
    els.copyBtn.textContent = original;
  }, 1400);
}

function downloadJson() {
  if (!state.lastPayload) return;
  const blob = new Blob([JSON.stringify(state.lastPayload, null, 2) + "\n"], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const suffix = (state.lastPayload.request_id || "result").slice(0, 8);
  link.href = url;
  link.download = `complaint-extraction-${suffix}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

async function refreshServiceStatus() {
  try {
    const response = await fetch("/ready", { cache: "no-store" });
    if (response.ok) {
      setStatus("pill-ok", "Service ready");
    } else if (response.status === 503) {
      setStatus("pill-warn", "Model not loaded");
    } else {
      setStatus("pill-warn", "Service degraded");
    }
  } catch (_err) {
    setStatus("pill-bad", "Service unreachable");
  }
}

async function loadSchemaInfo() {
  try {
    const response = await fetch("/api/v1/schema", { cache: "no-store" });
    if (!response.ok) return;
    const schema = await response.json();
    if (Number.isInteger(schema.max_input_chars) && schema.max_input_chars > 0) {
      state.maxChars = schema.max_input_chars;
      els.narrative.maxLength = state.maxChars;
      updateCharCount();
    }
    // Both the server and the address bar must agree before claiming anything about locality.
    const localAddress = ["127.0.0.1", "localhost"].includes(globalThis.location.hostname);
    els.localNote.hidden = !(schema.runs_locally === true && localAddress);
    els.demoNote.hidden = schema.demo_mode !== true;
    if (schema.api_key_required) {
      els.authHint.hidden = false;
      setSettingsOpen(true);
    }
  } catch (_err) {
    // Non-critical: keep defaults.
  }
}

function wireEvents() {
  els.settingsToggle.addEventListener("click", () => {
    setSettingsOpen(els.settingsPanel.hidden);
  });
  els.apiKey.addEventListener("input", saveApiKey);
  els.clearKey.addEventListener("click", () => {
    els.apiKey.value = "";
    saveApiKey();
    els.apiKey.focus();
  });

  els.narrative.addEventListener("input", updateCharCount);
  els.narrative.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      extract();
    }
  });

  els.extractBtn.addEventListener("click", extract);
  els.sampleBtn.addEventListener("click", () => {
    els.narrative.value = SAMPLES[state.sampleIndex % SAMPLES.length];
    state.sampleIndex += 1;
    updateCharCount();
    showError("");
    els.narrative.focus();
  });
  els.clearBtn.addEventListener("click", () => {
    els.narrative.value = "";
    updateCharCount();
    showError("");
    els.narrative.focus();
  });

  els.fileInput.addEventListener("change", async () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (!file) return;
    if (file.size > 1_000_000) {
      showError("That file is too large to be a complaint narrative.");
      els.fileInput.value = "";
      return;
    }
    try {
      const text = (await file.text()).trim();
      els.narrative.value = text.slice(0, state.maxChars);
      updateCharCount();
      showError(text.length > state.maxChars ? "File was truncated to the character limit." : "");
    } catch (_err) {
      showError("Could not read that file.");
    }
    els.fileInput.value = "";
  });

  els.copyBtn.addEventListener("click", copyJson);
  els.downloadBtn.addEventListener("click", downloadJson);
}

function init() {
  loadApiKey();
  updateCharCount();
  wireEvents();
  refreshServiceStatus();
  loadSchemaInfo();
}

init();
