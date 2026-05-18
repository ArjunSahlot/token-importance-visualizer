const ACCENTS = [38, 171, 214, 282, 14, 328, 54, 246];

const state = {
  trace: normalizeTrace({ tokens: [], messages: [] }, "empty"),
  runs: [],
  normalization: "per-run",
  intensity: 1,
  contextModalRunId: null,
  contextThreshold: 0,
};

const elements = {
  editor: document.querySelector("#threadEditor"),
  threadFile: document.querySelector("#threadFile"),
  importanceFiles: document.querySelector("#importanceFiles"),
  threadDropzone: document.querySelector("#threadDropzone"),
  importanceDropzone: document.querySelector("#importanceDropzone"),
  sampleButton: document.querySelector("#sampleButton"),
  clearRunsButton: document.querySelector("#clearRunsButton"),
  exportButton: document.querySelector("#exportButton"),
  normalizationMode: document.querySelector("#normalizationMode"),
  intensityRange: document.querySelector("#intensityRange"),
  comparisonGrid: document.querySelector("#comparisonGrid"),
  runList: document.querySelector("#runList"),
  threadStats: document.querySelector("#threadStats"),
  runStats: document.querySelector("#runStats"),
  tokenStats: document.querySelector("#tokenStats"),
  workspaceSummary: document.querySelector("#workspaceSummary"),
  contextModal: document.querySelector("#contextModal"),
  contextModalTitle: document.querySelector("#contextModalTitle"),
  contextModalSubtitle: document.querySelector("#contextModalSubtitle"),
  contextThreshold: document.querySelector("#contextThreshold"),
  contextThresholdStats: document.querySelector("#contextThresholdStats"),
  contextPreviewText: document.querySelector("#contextPreviewText"),
};

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function basename(fileName) {
  return fileName.replace(/\.[^.]+$/, "").replaceAll(/[_-]+/g, " ");
}

function clamp(value, min = 0, max = 1) {
  return Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
}

function readFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error);
    reader.readAsText(file);
  });
}

function normalizeTrace(data, source) {
  const tokensSource = Array.isArray(data) ? data : data.tokens || data.token_ids || [];
  const tokens = tokensSource.map((item, index) => {
    if (typeof item === "number") {
      return {
        index,
        id: item,
        text: `[id:${item}]`,
        role: null,
        kind: "unresolved",
      };
    }
    return {
      index: Number(item.index ?? index),
      id: Number(item.id ?? item.token_id ?? item.token ?? index),
      text: String(item.text ?? item.decoded ?? item.piece ?? ""),
      role: item.role ?? null,
      kind: item.kind || inferKind(item.text ?? "", item.role),
      importance: Number(item.importance ?? item.score ?? item.weight ?? NaN),
    };
  });

  const messages = Array.isArray(data.messages) && data.messages.length
    ? data.messages.map((message) => ({
        role: String(message.role || "trace"),
        start_token: Number(message.start_token ?? 0),
        end_token: Number(message.end_token ?? tokens.length),
      }))
    : inferMessages(tokens);

  return {
    format: data.format || "token-importance-trace",
    version: data.version || 1,
    model_path: data.model_path || data.model || "",
    source,
    tokens,
    messages,
    importances: Array.isArray(data.importances) ? data.importances : [],
    metadata: data.metadata || {},
  };
}

function inferKind(text, role) {
  const value = String(text || "").trim();
  if (value === "<|im_start|>" || value === "<|im_end|>") return "boundary";
  if (["system", "developer", "user", "assistant", "tool"].includes(value)) return "role";
  if (value.includes("<tool_call>") || value.includes("</tool_call>")) return "tool-call";
  if (value.includes("<tool_response>") || value.includes("</tool_response>")) return "tool-response";
  if (value.includes("<think>") || value.includes("</think>")) return "reasoning";
  if (role === "tool") return "tool-response";
  return "content";
}

function inferMessages(tokens) {
  const spans = [];
  let start = 0;
  let role = "trace";
  for (const token of tokens) {
    if (token.kind === "role") {
      if (token.index > start) spans.push({ role, start_token: start, end_token: token.index });
      role = token.text.trim() || "trace";
      start = token.index;
    }
  }
  if (tokens.length) spans.push({ role, start_token: start, end_token: tokens.length });
  return spans.length ? spans : [{ role: "trace", start_token: 0, end_token: tokens.length }];
}

function parseJsonFile(text, fileName) {
  const data = JSON.parse(text);
  if (Array.isArray(data)) {
    return { trace: normalizeTrace(data, fileName), runs: [] };
  }
  if (Array.isArray(data.tokens) || Array.isArray(data.token_ids)) {
    const trace = normalizeTrace(data, fileName);
    const runs = runsFromTrace(trace, fileName);
    const inlineScores = trace.tokens.map((token) => token.importance);
    if (inlineScores.some(Number.isFinite)) {
      runs.push(makeRun({
        label: data.label || basename(fileName),
        algorithm: data.algorithm || "inline",
        scores: inlineScores.map((score) => (Number.isFinite(score) ? score : 0)),
        source: fileName,
      }));
    }
    return { trace, runs };
  }
  return { trace: null, runs: [extractRun(data, fileName)] };
}

function runsFromTrace(trace, source) {
  return trace.importances.map((run, index) => makeRun({
    label: run.label || run.algorithm || `Run ${index + 1}`,
    algorithm: run.algorithm || "uploaded",
    scores: Array.isArray(run.scores) ? run.scores.map(Number) : [],
    rawScores: Array.isArray(run.raw_scores) ? run.raw_scores.map(Number) : [],
    source,
    hue: ACCENTS[index % ACCENTS.length],
  }));
}

function sampleRuns(trace) {
  const toolTerms = /tool_call|tool_response|list_directory|read_file|write_file|run_command|search_files|arguments|path/i;
  const attentionSurprisal = trace.tokens.map((token, index) => {
    const text = token.text || "";
    const kindSignal = token.kind === "tool-call" ? 0.96 : token.kind === "tool-response" ? 0.82 : token.kind === "reasoning" ? 0.58 : 0.18;
    const termSignal = toolTerms.test(text) ? 0.9 : 0;
    const positionSignal = index / Math.max(trace.tokens.length - 1, 1);
    return clamp(kindSignal * 0.58 + termSignal * 0.28 + positionSignal * 0.14);
  });
  const attentionFlow = trace.tokens.map((token, index) => {
    const text = token.text || "";
    const structural = ["boundary", "role"].includes(token.kind) ? 0.16 : 0;
    const tool = toolTerms.test(text) || token.kind.includes("tool") ? 0.88 : 0;
    const localPeak = (Math.sin(index * 0.47) + 1) * 0.08;
    return clamp(structural + tool + localPeak);
  });
  return [
    makeRun({
      label: "Attention Surprisal",
      algorithm: "attention-surprisal",
      scores: attentionSurprisal,
      source: "sample",
      hue: ACCENTS[0],
    }),
    makeRun({
      label: "Attention Flow",
      algorithm: "attention-flow",
      scores: attentionFlow,
      source: "sample",
      hue: ACCENTS[1],
    }),
  ];
}

function extractRun(data, fileName) {
  const label = data.label || data.name || data.title || data.algorithm || basename(fileName);
  const scores = data.scores || data.importances || data.weights || data.values;
  if (Array.isArray(scores)) {
    return makeRun({
      label,
      algorithm: data.algorithm || "uploaded",
      scores: scores.map(Number),
      source: fileName,
    });
  }
  if (Array.isArray(data.tokens)) {
    return makeRun({
      label,
      algorithm: data.algorithm || "uploaded",
      scores: data.tokens.map((token) =>
        Number(token.importance ?? token.score ?? token.weight ?? token.value ?? 0),
      ),
      source: fileName,
    });
  }
  throw new Error(`Could not find importance scores in ${fileName}.`);
}

function parseCsvRows(text, delimiter) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    const next = text[index + 1];
    if (char === '"' && quoted && next === '"') {
      cell += '"';
      index += 1;
    } else if (char === '"') {
      quoted = !quoted;
    } else if (char === delimiter && !quoted) {
      row.push(cell);
      cell = "";
    } else if ((char === "\n" || char === "\r") && !quoted) {
      if (char === "\r" && next === "\n") index += 1;
      row.push(cell);
      if (row.some((value) => value.trim())) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += char;
    }
  }
  row.push(cell);
  if (row.some((value) => value.trim())) rows.push(row);
  return rows;
}

function extractCsvRun(text, fileName) {
  const delimiter = fileName.endsWith(".tsv") ? "\t" : ",";
  const rows = parseCsvRows(text, delimiter);
  const header = rows[0]?.map((cell) => cell.trim().toLowerCase()) || [];
  const scoreIndex = header.findIndex((cell) => ["importance", "score", "weight", "value", "raw"].includes(cell));
  const dataRows = scoreIndex >= 0 ? rows.slice(1) : rows;
  const column = scoreIndex >= 0 ? scoreIndex : dataRows[0]?.length > 1 ? 1 : 0;
  return makeRun({
    label: basename(fileName),
    algorithm: "csv",
    scores: dataRows.map((row) => Number(row[column] || 0)),
    source: fileName,
  });
}

function makeRun({ label, algorithm, scores, rawScores = [], source, hue }) {
  return {
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    label,
    algorithm,
    scores,
    rawScores,
    source,
    hue: hue ?? ACCENTS[state.runs.length % ACCENTS.length],
  };
}

function normalizeValues(values, minOverride, maxOverride) {
  const finite = values.map(Number).filter(Number.isFinite);
  if (!finite.length) return values.map(() => 0);
  const min = Number.isFinite(minOverride) ? minOverride : Math.min(...finite);
  const max = Number.isFinite(maxOverride) ? maxOverride : Math.max(...finite);
  if (max === min) return values.map(() => 0);
  return values.map((value) => clamp((Number(value) - min) / (max - min)));
}

function getAlignedRuns() {
  const aligned = state.runs.map((run) => ({
    ...run,
    alignedRaw: state.trace.tokens.map((_, index) => Number(run.scores[index] ?? 0)),
  }));
  if (state.normalization === "global") {
    const all = aligned.flatMap((run) => run.alignedRaw).filter(Number.isFinite);
    const min = all.length ? Math.min(...all) : 0;
    const max = all.length ? Math.max(...all) : 1;
    return aligned.map((run) => ({ ...run, aligned: normalizeValues(run.alignedRaw, min, max) }));
  }
  if (state.normalization === "raw") {
    return aligned.map((run) => ({ ...run, aligned: run.alignedRaw.map((score) => clamp(score)) }));
  }
  return aligned.map((run) => ({ ...run, aligned: normalizeValues(run.alignedRaw) }));
}

function buildSparkline(scores) {
  const normalized = normalizeValues(scores);
  const bars = [];
  const bucketCount = 36;
  for (let index = 0; index < bucketCount; index += 1) {
    const start = Math.floor((index / bucketCount) * normalized.length);
    const end = Math.max(start + 1, Math.floor(((index + 1) / bucketCount) * normalized.length));
    const bucket = normalized.slice(start, end);
    const value = bucket.reduce((sum, score) => sum + score, 0) / Math.max(bucket.length, 1);
    bars.push(`<span style="height:${Math.max(2, Math.round(value * 34))}px; opacity:${0.24 + value * 0.6}"></span>`);
  }
  return bars.join("");
}

function renderToken(token, score, hue) {
  const weight = clamp(score * state.intensity);
  const tooltip = `Importance ${weight.toFixed(3)} · #${token.index}`;
  return `<span class="token-fragment kind-${escapeHtml(token.kind)}" data-importance="${weight.toFixed(3)}" aria-label="${escapeHtml(tooltip)}" style="--score:${weight.toFixed(4)}; --hue:${hue}">${escapeHtml(token.text)}</span>`;
}

function getRunById(runId) {
  return getAlignedRuns().find((run) => run.id === runId) || null;
}

function buildContextPreview(run, threshold) {
  if (!run) {
    return { text: "", kept: 0, total: state.trace.tokens.length };
  }
  const keptTokens = [];
  for (const token of state.trace.tokens) {
    const score = run.aligned[token.index] ?? 0;
    if (score >= threshold) keptTokens.push(token.text);
  }
  return {
    text: keptTokens.join(""),
    kept: keptTokens.length,
    total: state.trace.tokens.length,
  };
}

function renderContextModal() {
  const run = getRunById(state.contextModalRunId);
  const threshold = state.contextThreshold;
  const preview = buildContextPreview(run, threshold);
  const keptLabel = preview.total
    ? `${preview.kept}/${preview.total} tokens · ${Math.round((preview.kept / preview.total) * 100)}%`
    : "0 tokens";
  elements.contextThreshold.value = String(threshold);
  elements.contextThresholdStats.textContent = `${threshold.toFixed(2)} · ${keptLabel}`;
  elements.contextPreviewText.textContent = preview.text;
  elements.contextPreviewText.style.minHeight = preview.kept
    ? `${Math.max(140, Math.min(420, 96 + preview.kept * 1.4))}px`
    : "140px";
  if (run) {
    elements.contextModalTitle.textContent = "Context preview";
    elements.contextModalSubtitle.textContent = `${run.label} · ${run.algorithm || "uploaded"}`;
  }
}

function openContextModal(runId) {
  const run = getRunById(runId);
  if (!run) return;
  state.contextModalRunId = runId;
  state.contextThreshold = 0;
  renderContextModal();
  if (typeof elements.contextModal.showModal === "function") {
    elements.contextModal.showModal();
  }
}

function renderMessage(message, run) {
  const tokens = state.trace.tokens.slice(message.start_token, message.end_token);
  const average = tokens.reduce((sum, token) => sum + (run.aligned[token.index] || 0), 0) / Math.max(tokens.length, 1);
  return `
    <section class="trace-message">
      <div class="message-meta">
        <span class="role">${escapeHtml(message.role)}</span>
        <span>${tokens.length} tokens · ${average.toFixed(2)} avg</span>
      </div>
      <div class="trace-text">${tokens.map((token) => renderToken(token, run.aligned[token.index] ?? 0, run.hue)).join("")}</div>
    </section>
  `;
}

function renderComparison() {
  const runs = getAlignedRuns();
  if (!runs.length) {
    elements.comparisonGrid.innerHTML = `<div class="empty-state">Upload a scored trace or importance run</div>`;
    return;
  }
  elements.comparisonGrid.innerHTML = runs.map((run) => `
    <article class="run-column" style="--hue:${run.hue}">
      <header class="run-header">
        <div class="run-title-row">
          <h3>${escapeHtml(run.label)}</h3>
          <div class="run-header-actions">
            <button
              type="button"
              class="context-preview-button"
              data-open-context="${run.id}"
              aria-label="Open context preview for ${escapeHtml(run.label)}"
            >
              Context
            </button>
            <span class="coverage">${Math.min(run.scores.length, state.trace.tokens.length)}/${state.trace.tokens.length}</span>
          </div>
        </div>
        <div class="run-meta">${escapeHtml(run.algorithm || "uploaded")} · ${escapeHtml(state.normalization)}</div>
        <div class="sparkline" aria-hidden="true">${buildSparkline(run.aligned)}</div>
      </header>
      ${state.trace.messages.map((message) => renderMessage(message, run)).join("")}
    </article>
  `).join("");
}

function renderRunList() {
  elements.runList.innerHTML = state.runs.map((run) => `
    <div class="run-item" style="--hue:${run.hue}">
      <div class="run-swatch" aria-hidden="true"></div>
      <div>
        <input class="run-name-input" value="${escapeHtml(run.label)}" data-run-label="${run.id}" aria-label="Run name" />
        <div class="run-meta">${escapeHtml(run.source)} · ${run.scores.length} scores</div>
      </div>
      <button type="button" class="icon-button" data-remove-run="${run.id}" aria-label="Remove ${escapeHtml(run.label)}">x</button>
    </div>
  `).join("");
}

function renderStats() {
  const messageCount = state.trace.messages.length;
  const tokenCount = state.trace.tokens.length;
  elements.threadStats.textContent = `${messageCount} spans`;
  elements.tokenStats.textContent = `${tokenCount} tokens`;
  elements.runStats.textContent = `${state.runs.length} runs`;
  elements.workspaceSummary.textContent = `${tokenCount} tokenizer tokens · ${messageCount} agent spans`;
  elements.editor.value = state.trace.tokens.map((token) => token.text).join("");
}

function render() {
  renderStats();
  renderRunList();
  renderComparison();
}

async function handleTraceFile(file) {
  const text = await readFile(file);
  const parsed = parseJsonFile(text, file.name);
  if (parsed.trace) {
    state.trace = parsed.trace;
    state.runs = parsed.runs.length ? parsed.runs : [];
  } else {
    state.runs.push(...parsed.runs);
  }
  render();
}

async function handleImportanceFiles(files) {
  const runs = [];
  for (const file of files) {
    const text = await readFile(file);
    if (file.name.endsWith(".json")) {
      const parsed = parseJsonFile(text, file.name);
      if (parsed.trace && !state.trace.tokens.length) state.trace = parsed.trace;
      runs.push(...parsed.runs);
    } else {
      runs.push(extractCsvRun(text, file.name));
    }
  }
  state.runs.push(...runs);
  render();
}

async function loadSample() {
  const response = await fetch("./sample-agent-trace.json");
  if (!response.ok) {
    throw new Error(`Could not load sample trace (${response.status})`);
  }
  state.trace = normalizeTrace(await response.json(), "sample");
  const uploadedRuns = runsFromTrace(state.trace, "sample");
  state.runs = uploadedRuns.length ? uploadedRuns : sampleRuns(state.trace);
  render();
}

function downloadJson(fileName, payload) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function setupDropzone(label, callback) {
  label.addEventListener("dragover", (event) => {
    event.preventDefault();
    label.classList.add("drop-active");
  });
  label.addEventListener("dragleave", () => label.classList.remove("drop-active"));
  label.addEventListener("drop", (event) => {
    event.preventDefault();
    label.classList.remove("drop-active");
    const files = Array.from(event.dataTransfer.files || []);
    if (files.length) callback(files);
  });
}

elements.threadFile.addEventListener("change", (event) => {
  const [file] = event.target.files || [];
  if (file) handleTraceFile(file).catch((error) => alert(error.message));
  event.target.value = "";
});

elements.importanceFiles.addEventListener("change", (event) => {
  const files = Array.from(event.target.files || []);
  if (files.length) handleImportanceFiles(files).catch((error) => alert(error.message));
  event.target.value = "";
});

elements.sampleButton.addEventListener("click", () => {
  loadSample().catch((error) => alert(error.message));
});

elements.clearRunsButton.addEventListener("click", () => {
  state.runs = [];
  render();
});

elements.normalizationMode.addEventListener("change", () => {
  state.normalization = elements.normalizationMode.value;
  render();
  if (state.contextModalRunId && elements.contextModal.open) renderContextModal();
});

elements.comparisonGrid.addEventListener("click", (event) => {
  const runId = event.target.dataset.openContext;
  if (!runId) return;
  openContextModal(runId);
});

elements.contextThreshold.addEventListener("input", () => {
  state.contextThreshold = Number(elements.contextThreshold.value);
  renderContextModal();
});

elements.contextModal.addEventListener("close", () => {
  state.contextModalRunId = null;
});

elements.intensityRange.addEventListener("input", () => {
  state.intensity = Number(elements.intensityRange.value);
  renderComparison();
});

elements.exportButton.addEventListener("click", () => {
  downloadJson("token-importance-workspace.json", {
    ...state.trace,
    importances: state.runs.map((run) => ({
      label: run.label,
      algorithm: run.algorithm,
      scores: run.scores,
      raw_scores: run.rawScores,
    })),
  });
});

elements.runList.addEventListener("input", (event) => {
  const runId = event.target.dataset.runLabel;
  const run = state.runs.find((candidate) => candidate.id === runId);
  if (run) {
    run.label = event.target.value;
    renderComparison();
  }
});

elements.runList.addEventListener("click", (event) => {
  const runId = event.target.dataset.removeRun;
  if (!runId) return;
  state.runs = state.runs.filter((run) => run.id !== runId);
  render();
});

setupDropzone(elements.threadDropzone, ([file]) => handleTraceFile(file).catch((error) => alert(error.message)));
setupDropzone(elements.importanceDropzone, (files) =>
  handleImportanceFiles(files).catch((error) => alert(error.message)),
);

loadSample().catch(() => render());
