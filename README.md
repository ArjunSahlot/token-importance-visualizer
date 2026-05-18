# Token Importance Visualizer

An elegant local workspace for comparing token-importance runs over the same chat thread.

The project has two pieces:

- `web/`: a static browser interface for uploading/editing a chat thread and comparing multiple importance files side by side.
- `src/token_importance_visualizer/`: a small Python pipeline for scoring text with swappable algorithms and, with optional extras, generating text from local Hugging Face model directories under `models/`.

## Web Interface

Start a tiny local server from the repo root:

```bash
python3 -m http.server 4173 -d web
```

Then open [http://127.0.0.1:4173](http://127.0.0.1:4173).

The interface supports:

- Chat thread uploads as `.json`, `.txt`, `.md`, or `.markdown`.
- In-place thread editing.
- Multiple token-importance uploads as `.json`, `.csv`, or `.tsv`.
- Per-run, global, and raw-score normalization for side-by-side comparison.
- Workspace export back to JSON.

## Input Formats

Chat JSON can be an object with `messages`:

```json
{
  "messages": [
    { "role": "user", "content": "What changed?" },
    { "role": "assistant", "content": "The highlighted tokens changed." }
  ]
}
```

Importance JSON can use the pipeline output:

```json
{
  "label": "Lexical baseline",
  "algorithm": "lexical-salience",
  "tokens": [
    { "token": "The", "importance": 0.24 },
    { "token": "highlighted", "importance": 0.91 }
  ]
}
```

CSV and TSV files can use `token,importance`, `token,score`, or a single numeric score column.

## Pipeline

List local models and algorithms:

```bash
uv run tiv list-models --models-dir models
uv run tiv algorithms
```

Score an existing thread with the lightweight baseline:

```bash
uv run tiv score examples/chat-thread.json \
  --algorithm lexical-salience \
  --output examples/importance-lexical.json
```

Generate with a local model and score generated tokens by model surprise:

```bash
uv sync --extra generation
uv run --extra generation tiv generate \
  --model-dir models/qwen3-0.6b \
  --prompt "Explain why token attribution is useful." \
  --algorithm logprob-surprise \
  --output run.json
```

## Adding Algorithms

Add a class that implements `score(text, tokens, context)` in `src/token_importance_visualizer/algorithms/`, then register it in `src/token_importance_visualizer/algorithms/registry.py`.

Algorithms receive normalized display tokens plus optional model context, so simple heuristics and model-aware attribution methods can share the same output schema.
