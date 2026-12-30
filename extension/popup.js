"use strict";

const DEFAULT_BACKEND = "http://localhost:8000";

const FIELD_META = [
  ["product_group", "Product group"],
  ["issue", "Issue"],
  ["company", "Company"],
  ["amount_in_dispute", "Amount in dispute"],
  ["contacted_company_first", "Contacted company first"],
  ["requested_resolution", "Requested resolution"],
];

const SAMPLES = [
  "I was charged an unexpected $350 interest fee by Citi. I contacted the bank and want a refund.",
  "A collection agency keeps calling me about a debt I already paid in full. I sent a debt validation "
    + "letter and they never responded. Please stop calling me and remove this from my credit report.",
  "Someone opened a credit card in my name at Capital One without my permission. I disputed it with "
    + "Equifax but they did not investigate properly. I want this fraudulent account deleted.",
];

const els = {
  backendLabel: document.getElementById("backend-label"),
  settingsToggle: document.getElementById("settings-toggle"),
  settingsPanel: document.getElementById("settings-panel"),
  backendUrl: document.getElementById("backend-url"),
  apiKey: document.getElementById("api-key"),
  saveSettings: document.getElementById("save-settings"),
  forgetKey: document.getElementById("forget-key"),
  narrative: document.getElementById("narrative"),
  charCount: document.getElementById("char-count"),
  sampleBtn: document.getElementById("sample-btn"),
  clearBtn: document.getElementById("clear-btn"),
  extractBtn: document.getElementById("extract-btn"),
  error: document.getElementById("error"),
  result: document.getElementById("result"),
  validBadge: document.getElementById("valid-badge"),
  latency: document.getElementById("latency"),
  fields: document.getElementById("fields"),
  notesWrap: document.getElementById("notes-wrap"),
  notes: document.getElementById("notes"),
  rawJson: document.getElementById("raw-json"),
  copyBtn: document.getElementById("copy-btn"),
  requestId: document.getElementById("request-id"),
  openWeb: document.getElementById("open-web"),
};

const state = {
  backendUrl: DEFAULT_BACKEND,
  apiKey: "",
  maxChars: 20000,
  sampleIndex: 0,
  lastPayload: null,
  busy: false,
};

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = !message;
}

function showSettings(open) {
  els.settingsPanel.hidden = !open;
  els.settingsToggle.setAttribute("aria-expanded", String(open));
  if (open) {
    els.backendUrl.value = state.backendUrl;
    els.apiKey.value = state.apiKey;
  }
}

function normaliseBackend(raw) {
  let url;
  try {
    url = new URL(String(raw || "").trim());
  } catch (_err) {
    throw new Error("Enter a valid URL such as http://localhost:8000");
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error("The service URL must start with http:// or https://");
  }
  if (url.username || url.password) {
    throw new Error("Do not put credentials in the URL; use the API key field instead.");
  }
  if (url.pathname !== "/" && url.pathname !== "") {
    throw new Error("Use the service's base URL without a path.");
  }
  return url.origin;
}

function updateCharCount() {
  const length = els.narrative.value.length;
  els.charCount.textContent = `${length.toLocaleString()} / ${state.maxChars.toLocaleString()}`;
}

function formatValue(field, value) {
  if (value === null || value === undefined) {
    return { text: "Not stated", isNull: true };
  }
  if (typeof value === "boolean") {
    return { text: value ? "Yes" : "No", isNull: false };
  }
  if (field === "amount_in_dispute" && typeof value === "number") {
    return {
      text: value.toLocaleString(undefined, { style: "currency", currency: "USD", maximumFractionDigits: 2 }),
      isNull: false,
    };
  }
  return {
    text: String(value).replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase()),
    isNull: false,
  };
}

function renderResult(payload) {
  if (!payload || typeof payload !== "object") return;
  state.lastPayload = payload;
  els.result.hidden = false;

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
  els.requestId.textContent = payload.request_id ? `ID: ${String(payload.request_id).slice(0, 8)}…` : "";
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
    showSettings(true);
    return "API key missing or invalid. Open settings (⚙) and enter the server's API key.";
  }
  if (status === 413) return detail || "The narrative is too long for this server.";
  if (status === 422) return detail ? `Check the narrative: ${detail}` : "The narrative cannot be blank.";
  if (status === 429) return "Rate limit reached. Wait a moment and try again.";
  if (status === 503) return `The model is not ready yet (${detail || "service unavailable"}).`;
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

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 180000);
  try {
    const headers = { "Content-Type": "application/json" };
    if (state.apiKey) {
      headers["X-API-Key"] = state.apiKey;
    }
    const response = await fetch(`${state.backendUrl}/api/v1/extract`, {
      method: "POST",
      headers,
      body: JSON.stringify({ narrative }),
      signal: controller.signal,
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
    try {
      await chrome.storage.local.set({ lastResult: body });
    } catch (_err) {
      // Keeping the last result is a convenience; ignore storage failures.
    }
  } catch (err) {
    if (err && err.name === "AbortError") {
      showError("The request timed out after 3 minutes. Check the service or try a shorter wait.");
    } else {
      showError(`Could not reach ${state.backendUrl}. Check the service URL in settings (⚙), that the ` +
        "server is running, and that you allowed access to that host.");
    }
  } finally {
    clearTimeout(timer);
    state.busy = false;
    els.extractBtn.disabled = false;
    els.extractBtn.textContent = "Extract";
  }
}

async function saveSettings() {
  try {
    const backend = normaliseBackend(els.backendUrl.value);
    const url = new URL(backend);
    const pattern = `${url.protocol}//${url.hostname}/*`;
    let granted = false;
    try {
      granted = await chrome.permissions.request({ origins: [pattern] });
    } catch (_err) {
      granted = false;
    }
    if (!granted) {
      showError(`Access to ${url.protocol}//${url.hostname} was not granted, so the service URL was not saved.`);
      return;
    }
    state.backendUrl = backend;
    state.apiKey = els.apiKey.value.trim();
    await chrome.storage.local.set({ backendUrl: state.backendUrl, apiKey: state.apiKey });
    els.backendLabel.textContent = state.backendUrl;
    showSettings(false);
    showError("");
    await loadSchemaInfo();
  } catch (err) {
    showError(err && err.message ? err.message : "Could not save settings.");
  }
}

async function loadSchemaInfo() {
  try {
    const response = await fetch(`${state.backendUrl}/api/v1/schema`, { cache: "no-store" });
    if (!response.ok) return;
    const schema = await response.json();
    if (Number.isInteger(schema.max_input_chars) && schema.max_input_chars > 0) {
      state.maxChars = schema.max_input_chars;
      els.narrative.maxLength = state.maxChars;
      updateCharCount();
    }
  } catch (_err) {
    // Non-critical; keep defaults.
  }
}

async function copyJson() {
  if (!state.lastPayload) return;
  const text = JSON.stringify(state.lastPayload, null, 2);
  const original = els.copyBtn.textContent;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const helper = document.createElement("textarea");
      helper.value = text;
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

function wireEvents() {
  els.settingsToggle.addEventListener("click", () => {
    showSettings(els.settingsPanel.hidden);
  });
  els.saveSettings.addEventListener("click", saveSettings);
  els.forgetKey.addEventListener("click", async () => {
    els.apiKey.value = "";
    state.apiKey = "";
    try {
      await chrome.storage.local.remove("apiKey");
    } catch (_err) {
      // ignore
    }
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
  els.copyBtn.addEventListener("click", copyJson);
  els.openWeb.addEventListener("click", () => {
    chrome.tabs.create({ url: `${state.backendUrl}/` });
  });
}

async function init() {
  wireEvents();
  updateCharCount();
  try {
    const stored = await chrome.storage.local.get(["backendUrl", "apiKey", "lastResult"]);
    if (stored.backendUrl) {
      try {
        state.backendUrl = normaliseBackend(stored.backendUrl);
      } catch (_err) {
        state.backendUrl = DEFAULT_BACKEND;
      }
    }
    if (typeof stored.apiKey === "string") {
      state.apiKey = stored.apiKey;
    }
    els.backendLabel.textContent = state.backendUrl;
    els.backendLabel.title = state.backendUrl;
    els.backendUrl.value = state.backendUrl;
    els.apiKey.value = state.apiKey;
    if (stored.lastResult) {
      renderResult(stored.lastResult);
    }
  } catch (_err) {
    els.backendLabel.textContent = state.backendUrl;
  }
  loadSchemaInfo();
}

init();
