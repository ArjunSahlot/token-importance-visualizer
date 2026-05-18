const SAMPLE_THREAD = `system: Respond with crisp, grounded explanations.

user: Show me why token-level attribution is useful for reviewing a model answer.

assistant: Token importance makes the hidden shape of an answer visible. It highlights which words carried the decision, where the model leaned on context, and which phrases deserve a closer human read.`;

const ACCENTS = [32, 166, 214, 282, 47, 328, 18, 256];

const state = {
  threadText: SAMPLE_THREAD,
  messages: [],
  tokenStream: [],
  runs: [],
  normalization: "per-run",
  intensity: 1,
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

function parseThreadJson(data) {
  const source = Array.isArray(data)
    ? data
    : data.messages || data.thread || data.conversation || data.turns;
  if (!Array.isArray(source)) {
    throw new Error("No message array found.");
  }
  return source.map((item) => {
    if (typeof item === "string") {
      return { role: "user", content: item };
    }
    return {
      role: String(item.role || item.speaker || item.author || "user").toLowerCase(),
      content: String(item.content || item.text || item.message || ""),
    };
  });
}

function parseThreadText(text) {
  const trimmed = text.trim();
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      return parseThreadJson(JSON.parse(trimmed));
    } catch {
      // Fall through to role-prefixed parsing.
    }
  }

  const messages = [];
  let current = null;
  for (const line of text.split(/\r?\n/)) {
    const match = line.match(/^\s*(system|developer|user|assistant|tool)\s*:\s*(.*)$/i);
    if (match) {
      if (current && current.content.trim()) {
        messages.push({ role: current.role, content: current.content.trim() });
      }
      current = { role: match[1].toLowerCase(), content: match[2] };
    } else if (current) {
      current.content += `\n${line}`;
    } else if (line.trim()) {
      current = { role: "user", content: line };
    }
  }
  if (current && current.content.trim()) {
    messages.push({ role: current.role, content: current.content.trim() });
  }
  return messages.length ? messages : [{ role: "user", content: text }];
}

function threadToEditableText(messages) {
  return messages.map((message) => `${message.role}: ${message.content}`).join("\n\n");
}

function tokenizeContent(text, messageIndex) {
  const tokens = [];
  const pattern = /\S+\s*/g;
  let match;
  while ((match = pattern.exec(text))) {
    const raw = match[0];
    const token = raw.trimEnd();
    if (!token) continue;
    tokens.push({
      token,
      messageIndex,
      start: match.index,
      end: match.index + token.length,
      globalIndex: 0,
    });
  }
  return tokens;
}

function rebuildThread() {
  state.messages = parseThreadText(state.threadText);
  state.tokenStream = state.messages.flatMap((message, messageIndex) =>
    tokenizeContent(message.content, messageIndex),
  );
  state.tokenStream.forEach((token, index) => {
    token.globalIndex = index;
  });
}

function normalizeValues(values, minOverride, maxOverride) {
  const finite = values.map((value) => Number(value)).filter(Number.isFinite);
  if (!finite.length) return values.map(() => 0);
  const min = Number.isFinite(minOverride) ? minOverride : Math.min(...finite);
  const max = Number.isFinite(maxOverride) ? maxOverride : Math.max(...finite);
  if (max === min) return values.map(() => 0);
  return values.map((value) => clamp((Number(value) - min) / (max - min)));
}

function alignRunScores(run) {
  const rawScores = run.scores.map((score) => Number(score)).filter(Number.isFinite);
  const contentTokens = state.tokenStream;
  if (!contentTokens.length) return [];

  const hasRoleTokens = run.tokens.some((token) => /^(system|developer|user|assistant|tool):$/i.test(token));
  const sourceScores = hasRoleTokens
    ? run.tokens.reduce((scores, token, index) => {
        if (!/^(system|developer|user|assistant|tool):$/i.test(token)) {
          scores.push(rawScores[index] ?? 0);
        }
        return scores;
      }, [])
    : rawScores;

  return contentTokens.map((_, index) => sourceScores[index] ?? 0);
}

function getAlignedRuns() {
  const aligned = state.runs.map((run) => ({
    ...run,
    alignedRaw: alignRunScores(run),
  }));
  if (state.normalization === "global") {
    const allScores = aligned.flatMap((run) => run.alignedRaw).filter(Number.isFinite);
    const min = allScores.length ? Math.min(...allScores) : 0;
    const max = allScores.length ? Math.max(...allScores) : 1;
    return aligned.map((run) => ({ ...run, aligned: normalizeValues(run.alignedRaw, min, max) }));
  }
  if (state.normalization === "raw") {
    return aligned.map((run) => ({ ...run, aligned: run.alignedRaw.map((score) => clamp(score)) }));
  }
  return aligned.map((run) => ({ ...run, aligned: normalizeValues(run.alignedRaw) }));
}

function buildSparkline(scores) {
  const normalized = normalizeValues(scores);
  if (!normalized.length) {
    return "";
  }
  const bars = [];
  const bucketCount = 28;
  for (let index = 0; index < bucketCount; index += 1) {
    const start = Math.floor((index / bucketCount) * normalized.length);
    const end = Math.max(start + 1, Math.floor(((index + 1) / bucketCount) * normalized.length));
    const bucket = normalized.slice(start, end);
    const value = bucket.reduce((sum, score) => sum + score, 0) / bucket.length;
    bars.push(`<span style="height:${Math.max(2, Math.round(value * 40))}px; opacity:${0.24 + value * 0.62}"></span>`);
  }
  return bars.join("");
}

function renderRunList() {
  elements.runList.innerHTML = state.runs
    .map(
      (run) => `
        <div class="run-item" style="--hue:${run.hue}">
          <div class="run-swatch" aria-hidden="true"></div>
          <div>
            <input class="run-name-input" value="${escapeHtml(run.label)}" data-run-label="${run.id}" aria-label="Run name" />
            <div class="run-meta">${escapeHtml(run.source)} · ${run.scores.length} scores</div>
          </div>
          <button type="button" class="icon-button" data-remove-run="${run.id}" aria-label="Remove ${escapeHtml(run.label)}">x</button>
        </div>
      `,
    )
    .join("");
}

function renderToken(token, score, hue) {
  const alpha = 0.05 + score * 0.48 * state.intensity;
  const glow = 2 + score * 24 * state.intensity;
  const lift = score * 9 * state.intensity;
  const scoreLabel = score < 0.08 ? "low" : "active";
  return `<span class="token" data-score="${scoreLabel}" title="${escapeHtml(token.token)} · ${score.toFixed(3)}" style="--score:${score.toFixed(4)}; --hue:${hue}; --alpha:${alpha.toFixed(4)}; --glow:${glow.toFixed(1)}px; --lift:${lift.toFixed(1)}px">${escapeHtml(token.token)}</span> `;
}

function renderMessage(message, messageIndex, run) {
  const tokens = state.tokenStream.filter((token) => token.messageIndex === messageIndex);
  const tokenHtml = tokens
    .map((token) => renderToken(token, run.aligned[token.globalIndex] ?? 0, run.hue))
    .join("");
  const average =
    tokens.reduce((sum, token) => sum + (run.aligned[token.globalIndex] || 0), 0) /
    Math.max(tokens.length, 1);
  return `
    <section class="message">
      <div class="message-meta">
        <span class="role">${escapeHtml(message.role)}</span>
        <span>${tokens.length} tokens · ${average.toFixed(2)} avg</span>
      </div>
      <div class="thread-body token-flow">${tokenHtml}</div>
    </section>
  `;
}

function renderComparison() {
  const alignedRuns = getAlignedRuns();
  if (!alignedRuns.length) {
    elements.comparisonGrid.innerHTML = `<div class="empty-state">No importance runs loaded</div>`;
    return;
  }

  elements.comparisonGrid.innerHTML = alignedRuns
    .map((run) => {
      const covered = Math.min(
        run.scores.filter((score) => Number.isFinite(Number(score))).length,
        state.tokenStream.length,
      );
      return `
        <article class="run-column" style="--hue:${run.hue}">
          <header class="run-header">
            <div class="run-title-row">
              <h3>${escapeHtml(run.label)}</h3>
              <span class="coverage">${covered}/${state.tokenStream.length}</span>
            </div>
            <div class="run-meta">${escapeHtml(run.algorithm || "uploaded")} · ${escapeHtml(state.normalization)}</div>
            <div class="sparkline" aria-hidden="true">${buildSparkline(run.aligned)}</div>
          </header>
          ${state.messages.map((message, index) => renderMessage(message, index, run)).join("")}
        </article>
      `;
    })
    .join("");
}

function renderStats() {
  const messageCount = state.messages.length;
  const tokenCount = state.tokenStream.length;
  elements.threadStats.textContent = `${messageCount} ${messageCount === 1 ? "message" : "messages"}`;
  elements.tokenStats.textContent = `${tokenCount} ${tokenCount === 1 ? "token" : "tokens"}`;
  elements.runStats.textContent = `${state.runs.length} ${state.runs.length === 1 ? "run" : "runs"}`;
  elements.workspaceSummary.textContent = `${tokenCount} tokens across ${messageCount} messages`;
}

function render() {
  rebuildThread();
  renderStats();
  renderRunList();
  renderComparison();
}

function makeRun({ label, tokens = [], scores = [], source = "uploaded", algorithm = "", hue }) {
  const id = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return {
    id,
    label,
    tokens,
    scores,
    source,
    algorithm,
    hue: hue ?? ACCENTS[state.runs.length % ACCENTS.length],
  };
}

function extractJsonRun(data, fileName) {
  const label = data.label || data.name || data.title || data.algorithm || basename(fileName);
  const algorithm = data.algorithm || data.metadata?.algorithm || "";

  if (Array.isArray(data)) {
    if (data.every((item) => typeof item === "number")) {
      return makeRun({ label, scores: data, source: fileName, algorithm });
    }
    return makeRun({
      label,
      source: fileName,
      algorithm,
      tokens: data.map((item) => String(item.token || item.text || item[0] || "")),
      scores: data.map((item) => Number(item.importance ?? item.score ?? item.weight ?? item.value ?? item.raw ?? item[1] ?? 0)),
    });
  }

  if (Array.isArray(data.tokens) && Array.isArray(data.importances)) {
    return makeRun({
      label,
      source: fileName,
      algorithm,
      tokens: data.tokens.map(String),
      scores: data.importances.map(Number),
    });
  }

  if (Array.isArray(data.tokens)) {
    const tokens = data.tokens;
    if (tokens.every((item) => typeof item === "number")) {
      return makeRun({ label, source: fileName, algorithm, scores: tokens });
    }
    return makeRun({
      label,
      source: fileName,
      algorithm,
      tokens: tokens.map((item) => String(typeof item === "string" ? item : item.token || item.text || "")),
      scores: tokens.map((item) =>
        Number(
          typeof item === "number"
            ? item
            : item.importance ?? item.score ?? item.weight ?? item.value ?? item.raw ?? 0,
        ),
      ),
    });
  }

  const scores = data.importances || data.scores || data.weights || data.values;
  if (Array.isArray(scores)) {
    return makeRun({ label, source: fileName, algorithm, scores: scores.map(Number) });
  }

  throw new Error(`Could not find scores in ${fileName}.`);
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
  if (!rows.length) throw new Error(`No rows found in ${fileName}.`);
  const header = rows[0].map((cell) => cell.trim().toLowerCase());
  const scoreIndex = header.findIndex((cell) => ["importance", "score", "weight", "value", "raw"].includes(cell));
  const tokenIndex = header.findIndex((cell) => ["token", "text"].includes(cell));
  const dataRows = scoreIndex >= 0 ? rows.slice(1) : rows;
  const fallbackScoreIndex = scoreIndex >= 0 ? scoreIndex : dataRows[0]?.length > 1 ? 1 : 0;
  const fallbackTokenIndex = tokenIndex >= 0 ? tokenIndex : dataRows[0]?.length > 1 ? 0 : -1;
  return makeRun({
    label: basename(fileName),
    source: fileName,
    algorithm: "csv",
    tokens: fallbackTokenIndex >= 0 ? dataRows.map((row) => String(row[fallbackTokenIndex] || "")) : [],
    scores: dataRows.map((row) => Number(row[fallbackScoreIndex] || 0)),
  });
}

async function handleThreadFile(file) {
  const text = await readFile(file);
  try {
    if (file.name.endsWith(".json")) {
      state.threadText = threadToEditableText(parseThreadJson(JSON.parse(text)));
    } else {
      state.threadText = text;
    }
  } catch (error) {
    state.threadText = text;
    console.warn(error);
  }
  elements.editor.value = state.threadText;
  render();
}

async function handleImportanceFiles(files) {
  const parsedRuns = [];
  for (const file of files) {
    const text = await readFile(file);
    const run = file.name.endsWith(".json")
      ? extractJsonRun(JSON.parse(text), file.name)
      : extractCsvRun(text, file.name);
    parsedRuns.push(run);
  }
  state.runs.push(...parsedRuns);
  render();
}

function sampleScoreSets(tokens) {
  const keywords = new Set(["token", "importance", "attribution", "hidden", "decision", "context", "human"]);
  const lexical = tokens.map((token) => {
    const clean = token.token.toLowerCase().replace(/[^a-z0-9]/g, "");
    return (Math.min(clean.length / 12, 1) + (keywords.has(clean) ? 0.85 : 0)) / 1.85;
  });
  const context = tokens.map((token, index) => {
    const clean = token.token.toLowerCase();
    const phraseSignal = /model|answer|context|reviewing|visible/.test(clean) ? 0.9 : 0.1;
    return clamp(phraseSignal * 0.7 + (index / Math.max(tokens.length - 1, 1)) * 0.3);
  });
  const contrast = tokens.map((token, index) => {
    const clean = token.token.toLowerCase();
    const pulse = (Math.sin(index * 1.45) + 1) / 2;
    const semantic = /hidden|shape|decision|phrases|closer/.test(clean) ? 1 : 0;
    return clamp(pulse * 0.38 + semantic * 0.62);
  });
  return { lexical, context, contrast };
}

function loadSample() {
  state.threadText = SAMPLE_THREAD;
  elements.editor.value = state.threadText;
  rebuildThread();
  const samples = sampleScoreSets(state.tokenStream);
  state.runs = [
    makeRun({
      label: "Lexical baseline",
      source: "sample",
      algorithm: "lexical-salience",
      tokens: state.tokenStream.map((token) => token.token),
      scores: samples.lexical,
      hue: ACCENTS[0],
    }),
    makeRun({
      label: "Context-sensitive",
      source: "sample",
      algorithm: "attention-rollout",
      tokens: state.tokenStream.map((token) => token.token),
      scores: samples.context,
      hue: ACCENTS[1],
    }),
    makeRun({
      label: "Contrastive probe",
      source: "sample",
      algorithm: "gradient-proxy",
      tokens: state.tokenStream.map((token) => token.token),
      scores: samples.contrast,
      hue: ACCENTS[2],
    }),
  ];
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

elements.editor.addEventListener("input", () => {
  state.threadText = elements.editor.value;
  render();
});

elements.threadFile.addEventListener("change", (event) => {
  const [file] = event.target.files || [];
  if (file) handleThreadFile(file);
  event.target.value = "";
});

elements.importanceFiles.addEventListener("change", (event) => {
  const files = Array.from(event.target.files || []);
  if (files.length) handleImportanceFiles(files).catch((error) => alert(error.message));
  event.target.value = "";
});

elements.sampleButton.addEventListener("click", loadSample);

elements.clearRunsButton.addEventListener("click", () => {
  state.runs = [];
  render();
});

elements.normalizationMode.addEventListener("change", () => {
  state.normalization = elements.normalizationMode.value;
  render();
});

elements.intensityRange.addEventListener("input", () => {
  state.intensity = Number(elements.intensityRange.value);
  renderComparison();
});

elements.exportButton.addEventListener("click", () => {
  downloadJson("token-importance-workspace.json", {
    messages: state.messages,
    runs: state.runs.map(({ id, hue, ...run }) => run),
    normalization: state.normalization,
  });
});

elements.runList.addEventListener("input", (event) => {
  const runId = event.target.dataset.runLabel;
  if (!runId) return;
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

setupDropzone(elements.threadDropzone, ([file]) => handleThreadFile(file));
setupDropzone(elements.importanceDropzone, (files) =>
  handleImportanceFiles(files).catch((error) => alert(error.message)),
);

loadSample();
