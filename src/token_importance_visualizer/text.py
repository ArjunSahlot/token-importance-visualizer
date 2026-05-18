"""Text parsing and token segmentation helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from token_importance_visualizer.schemas import Thread, ThreadMessage, TokenScore

TOKEN_PATTERN = re.compile(r"\S+\s*")


def segment_text(text: str) -> list[TokenScore]:
    """Split text into display tokens while preserving character offsets."""

    tokens: list[TokenScore] = []
    for index, match in enumerate(TOKEN_PATTERN.finditer(text)):
        raw_token = match.group(0)
        display_token = raw_token.rstrip()
        if not display_token:
            continue
        tokens.append(
            TokenScore(
                token=display_token,
                importance=0.0,
                index=index,
                start=match.start(),
                end=match.start() + len(display_token),
            )
        )
    return tokens


def thread_from_text(text: str) -> Thread:
    """Parse a simple role-prefixed chat transcript into messages."""

    messages: list[ThreadMessage] = []
    current_role: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_role, current_lines
        if current_role and current_lines:
            messages.append(ThreadMessage(role=current_role, content="\n".join(current_lines).strip()))
        current_role = None
        current_lines = []

    for line in text.splitlines():
        role_match = re.match(r"^\s*(system|user|assistant|tool|developer)\s*:\s*(.*)$", line, re.I)
        if role_match:
            flush()
            current_role = role_match.group(1).lower()
            current_lines = [role_match.group(2)]
        elif current_role:
            current_lines.append(line)
        elif line.strip():
            current_role = "user"
            current_lines = [line]

    flush()
    if not messages and text.strip():
        messages.append(ThreadMessage(role="user", content=text.strip()))
    return Thread(messages=messages)


def thread_from_json(data: Any) -> Thread:
    """Parse common JSON chat formats."""

    if isinstance(data, list):
        messages = data
    elif isinstance(data, dict):
        messages = data.get("messages") or data.get("thread") or data.get("conversation")
    else:
        messages = None

    if not isinstance(messages, list):
        raise ValueError("Expected a message array or an object containing messages/thread/conversation.")

    parsed: list[ThreadMessage] = []
    for item in messages:
        if isinstance(item, str):
            parsed.append(ThreadMessage(role="user", content=item))
            continue
        if not isinstance(item, dict):
            raise ValueError("Each message must be a string or object.")
        role = str(item.get("role") or item.get("speaker") or item.get("author") or "user").lower()
        content = item.get("content") or item.get("text") or item.get("message") or ""
        parsed.append(ThreadMessage(role=role, content=str(content)))

    return Thread(messages=parsed)


def load_thread(path: str | Path) -> Thread:
    """Load a thread from JSON, Markdown, or plain text."""

    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        return thread_from_json(json.loads(text))
    return thread_from_text(text)


def apply_scores(tokens: Iterable[TokenScore], raw_scores: Iterable[float]) -> list[TokenScore]:
    """Attach normalized scores to an existing token sequence."""

    token_list = list(tokens)
    score_list = [float(score) for score in raw_scores]
    if not token_list:
        return []
    if len(score_list) < len(token_list):
        score_list.extend([0.0] * (len(token_list) - len(score_list)))
    score_list = score_list[: len(token_list)]
    normalized = normalize_scores(score_list)
    return [
        TokenScore(
            token=token.token,
            importance=normalized[index],
            index=token.index,
            start=token.start,
            end=token.end,
            message_index=token.message_index,
            raw=score_list[index],
        )
        for index, token in enumerate(token_list)
    ]


def normalize_scores(scores: Iterable[float]) -> list[float]:
    """Normalize arbitrary scores into the [0, 1] range."""

    values = [max(0.0, float(score)) for score in scores]
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high == low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]
