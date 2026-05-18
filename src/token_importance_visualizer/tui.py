"""Simple terminal interface for generating agent token traces."""

from __future__ import annotations

import shlex
from pathlib import Path

from token_importance_visualizer.agent import AgentTraceGenerator, AgentRun
from token_importance_visualizer.trace import write_json


HELP = """Commands:
  /help                         Show this help
  /export PATH                  Export last run as decoded token trace
  /export-ids PATH              Export last run as raw token ID list
  /export-scored PATH [ALG]      Export last run with model-aware importances
  /quit                         Exit

Any other input is sent as a user task to the local agent.
"""


def run_agent_tui(
    *,
    model_dir: str,
    workspace: str = ".",
    device: str | None = None,
    max_rounds: int = 4,
    max_new_tokens: int = 512,
) -> None:
    generator = AgentTraceGenerator(model_dir, workspace=workspace, device=device)
    last_run: AgentRun | None = None

    print("Token Importance Agent TUI")
    print(f"model: {model_dir}")
    print(f"workspace: {Path(workspace).resolve()}")
    print(HELP)

    while True:
        try:
            user_input = input("tiv> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user_input:
            continue
        if user_input in {"/quit", "/exit"}:
            return
        if user_input == "/help":
            print(HELP)
            continue
        if user_input.startswith("/export"):
            last_run = _handle_export(user_input, last_run, generator)
            continue

        last_run = generator.generate(
            user_input,
            max_rounds=max_rounds,
            max_new_tokens=max_new_tokens,
        )
        print()
        for turn in last_run.turns:
            if turn.role == "user":
                continue
            print(f"[{turn.role}]")
            print(turn.content)
            print()
        print(f"trace tokens: {len(last_run.trace.tokens):,}")
        print()


def _handle_export(command: str, last_run: AgentRun | None, generator: AgentTraceGenerator) -> AgentRun | None:
    if last_run is None:
        print("No trace yet. Send a task first.")
        return last_run
    parts = shlex.split(command)
    mode = parts[0]
    if len(parts) < 2:
        print("Missing output path.")
        return last_run
    output = parts[1]
    if mode == "/export":
        write_json(output, last_run.trace.asdict())
        print(f"wrote decoded trace: {output}")
        return last_run
    if mode == "/export-ids":
        write_json(output, last_run.trace.token_ids)
        print(f"wrote raw token IDs: {output}")
        return last_run
    if mode == "/export-scored":
        algorithm = parts[2] if len(parts) > 2 else "attention-surprisal"
        scored = generator.score_run(last_run, algorithm=algorithm)
        write_json(output, scored.asdict())
        print(f"wrote scored trace: {output}")
        return AgentRun(transcript=last_run.transcript, trace=scored, turns=last_run.turns)
    print(f"Unknown export command: {mode}")
    return last_run
