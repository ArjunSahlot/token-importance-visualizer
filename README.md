# Token Importance Visualizer

An elegant local workspace for comparing model-aware importances over tokenizer-level agent traces.

The project has two pieces:

- `web/`: a static browser interface for uploading decoded token traces and comparing multiple importance runs side by side.
- `src/token_importance_visualizer/`: a Python toolkit for agent-style trace generation, raw token decoding, and model-aware token scoring.

## Web Interface

Start a tiny local server from the repo root:

```bash
python3 -m http.server 4173 -d web
```

Then open [http://127.0.0.1:4173](http://127.0.0.1:4173).

The interface supports:

- Decoded token trace uploads as `.json`.
- Raw token ID list uploads for inspection; decode them first with the CLI for normal text rendering.
- Multiple token-importance uploads as scored trace `.json`, score-vector `.json`, `.csv`, or `.tsv`.
- Per-run, global, and raw-score normalization for side-by-side comparison.
- Workspace export back to JSON.

## Input Formats

The fundamental input is a token ID list like `test.json`:

```json
[248045, 8678, 198, 2523]
```

Decode it with the tokenizer before visualizing:

```bash
uv run tiv decode-tokens test.json \
  --model-dir models/qwen-3.5-2b \
  --output trace.json
```

A decoded trace contains token IDs, decoded token text pieces, inferred agent spans, and optional importance runs:

```json
{
  "format": "token-importance-trace",
  "model_path": "models/qwen-3.5-2b",
  "tokens": [
    { "index": 0, "id": 248045, "text": "<|im_start|>", "kind": "boundary" },
    { "index": 1, "id": 8678, "text": "system", "kind": "role" }
  ],
  "importances": [
    { "label": "Attention Surprisal", "algorithm": "attention-surprisal", "scores": [0.1, 0.4] }
  ]
}
```

CSV and TSV importance files can use `token,importance`, `token,score`, or a single numeric score column. Scores align by token index.

## Agent TUI

Generate traces in the tool-using agent format:

```bash
uv run tiv agent-tui --model-dir models/qwen-3.5-2b --workspace .
```

Inside the TUI:

- `/export trace.json` writes a decoded trace.
- `/export-ids tokens.json` writes the raw token ID list.
- `/export-scored scored.json attention-surprisal` writes a decoded trace with model-aware importances.

The generator uses the agent harness format with `<|im_start|>`, `<tool_call>`, and `<tool_response>` spans so tool decisions and tool outputs can be weighted and visualized.

## Scoring

List model-aware algorithms:

```bash
uv run tiv algorithms
```

Add importances to a raw token list or decoded trace:

```bash
uv run tiv score-tokens test.json \
  --model-dir models/qwen-3.5-2b \
  --algorithm attention-surprisal \
  --output scored-trace.json
```

Available algorithms:

- `attention-flow`: scores tokens by how much later positions attend back to them across returned attention layers.
- `surprisal`: scores tokens by next-token negative log probability under the local model.
- `attention-surprisal`: default blend of attention-flow and surprisal.

## Adding Algorithms

Add a model-aware scorer in `src/token_importance_visualizer/model_scoring.py`, then add its name to `MODEL_AWARE_ALGORITHMS`.

Algorithms operate over tokenizer token IDs, use the known local model, and export scores aligned by token index.
