"""Command-line entry points for local model generation and scoring."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from token_importance_visualizer.model_scoring import list_model_algorithms, score_trace
from token_importance_visualizer.modeling import discover_models
from token_importance_visualizer.pipeline import ImportancePipeline
from token_importance_visualizer.trace import load_or_decode_trace, trace_with_importance
from token_importance_visualizer.tui import run_agent_tui


def _write_json(payload: object, output: str | None) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tiv", description="Token importance visualizer utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("algorithms", help="List available importance algorithms")

    list_models = subparsers.add_parser("list-models", help="List local model directories")
    list_models.add_argument("--models-dir", default="models")

    score = subparsers.add_parser("score", help="Score an existing chat thread or text file")
    score.add_argument("input", help="Path to a JSON, Markdown, or text thread")
    score.add_argument("--algorithm", default="lexical-salience")
    score.add_argument("--label")
    score.add_argument("--output")

    generate = subparsers.add_parser("generate", help="Generate text and score generated tokens")
    generate.add_argument("--model-dir", required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--algorithm", default="logprob-surprise")
    generate.add_argument("--max-new-tokens", type=int, default=128)
    generate.add_argument("--temperature", type=float, default=0.7)
    generate.add_argument("--top-p", type=float, default=0.9)
    generate.add_argument("--label")
    generate.add_argument("--output")

    decode = subparsers.add_parser("decode-tokens", help="Decode raw token IDs into a tokenizer-level trace")
    decode.add_argument("input", help="Path to a raw token ID list or trace JSON")
    decode.add_argument("--model-dir", default="models/qwen-3.5-2b")
    decode.add_argument("--output")

    score_tokens = subparsers.add_parser("score-tokens", help="Add model-aware importances to a token trace")
    score_tokens.add_argument("input", help="Path to raw token IDs or a decoded trace")
    score_tokens.add_argument("--model-dir", default="models/qwen-3.5-2b")
    score_tokens.add_argument("--algorithm", default="attention-surprisal", choices=list_model_algorithms())
    score_tokens.add_argument("--window-size", type=int, default=1024)
    score_tokens.add_argument("--stride", type=int, default=768)
    score_tokens.add_argument("--device", default=None)
    score_tokens.add_argument("--output")

    agent_tui = subparsers.add_parser("agent-tui", help="Open a simple TUI for generating agent token traces")
    agent_tui.add_argument("--model-dir", default="models/qwen-3.5-2b")
    agent_tui.add_argument("--workspace", default=".")
    agent_tui.add_argument("--device", default=None)
    agent_tui.add_argument("--max-rounds", type=int, default=4)
    agent_tui.add_argument("--max-new-tokens", type=int, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "algorithms":
        for name in list_model_algorithms():
            print(name)
        return 0

    if args.command == "list-models":
        for path in discover_models(args.models_dir):
            print(path)
        return 0

    if args.command == "score":
        run = ImportancePipeline(args.algorithm).score_thread(args.input, label=args.label)
        _write_json(run.asdict(), args.output)
        return 0

    if args.command == "generate":
        run = ImportancePipeline(args.algorithm).generate_and_score(
            model_dir=args.model_dir,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            label=args.label,
        )
        _write_json(run.asdict(), args.output)
        return 0

    if args.command == "decode-tokens":
        trace = load_or_decode_trace(args.input, model_dir=args.model_dir)
        _write_json(trace.asdict(), args.output)
        return 0

    if args.command == "score-tokens":
        trace = load_or_decode_trace(args.input, model_dir=args.model_dir)
        importance = score_trace(
            trace,
            model_dir=args.model_dir,
            algorithm=args.algorithm,
            window_size=args.window_size,
            stride=args.stride,
            device=args.device,
        )
        _write_json(trace_with_importance(trace, importance).asdict(), args.output)
        return 0

    if args.command == "agent-tui":
        run_agent_tui(
            model_dir=args.model_dir,
            workspace=args.workspace,
            device=args.device,
            max_rounds=args.max_rounds,
            max_new_tokens=args.max_new_tokens,
        )
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
