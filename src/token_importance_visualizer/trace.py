"""Token-list trace loading, decoding, and export helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from token_importance_visualizer.schemas import ImportanceSet, TokenRecord, TokenTrace, TraceMessage

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
KNOWN_ROLES = {"system", "developer", "user", "assistant", "tool"}


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_token_ids(path: str | Path) -> list[int]:
    """Load raw token IDs from a list or a trace-like JSON object."""

    data = read_json(path)
    if isinstance(data, list):
        if not all(isinstance(item, int) for item in data):
            raise ValueError("Raw token-list JSON must contain integers only.")
        return list(data)

    if not isinstance(data, dict):
        raise ValueError("Expected a token ID list or token trace object.")

    if isinstance(data.get("token_ids"), list):
        return [int(token_id) for token_id in data["token_ids"]]

    tokens = data.get("tokens")
    if isinstance(tokens, list):
        if all(isinstance(item, int) for item in tokens):
            return [int(item) for item in tokens]
        if all(isinstance(item, dict) and "id" in item for item in tokens):
            return [int(item["id"]) for item in tokens]

    raise ValueError("Could not find token IDs. Expected token_ids or tokens.")


def load_trace(path: str | Path) -> TokenTrace | None:
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("tokens"), list):
        return None
    tokens: list[TokenRecord] = []
    for index, item in enumerate(data["tokens"]):
        if isinstance(item, int):
            return None
        tokens.append(
            TokenRecord(
                index=int(item.get("index", index)),
                id=int(item["id"]),
                text=str(item.get("text", "")),
                role=item.get("role"),
                kind=str(item.get("kind", "content")),
                start=item.get("start"),
                end=item.get("end"),
            )
        )
    messages = [
        TraceMessage(
            role=str(item.get("role", "")),
            start_token=int(item.get("start_token", 0)),
            end_token=int(item.get("end_token", 0)),
            text=str(item.get("text", "")),
        )
        for item in data.get("messages", [])
        if isinstance(item, dict)
    ]
    importances = [
        ImportanceSet(
            label=str(item.get("label", item.get("algorithm", "importance"))),
            algorithm=str(item.get("algorithm", "unknown")),
            scores=[float(score) for score in item.get("scores", [])],
            raw_scores=[float(score) for score in item.get("raw_scores", [])],
            metadata=dict(item.get("metadata", {})),
            created_at=str(item.get("created_at", "")) or ImportanceSet("x", "x", []).created_at,
        )
        for item in data.get("importances", [])
        if isinstance(item, dict)
    ]
    return TokenTrace(
        tokens=tokens,
        model_path=data.get("model_path") or data.get("model"),
        messages=messages,
        importances=importances,
        metadata=dict(data.get("metadata", {})),
    )


def load_tokenizer(model_dir: str | Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install generation extras first: uv sync --extra generation") from exc
    return AutoTokenizer.from_pretrained(Path(model_dir), trust_remote_code=True)


def decode_token_texts(token_ids: list[int], model_dir: str | Path) -> list[str]:
    tokenizer = load_tokenizer(model_dir)
    return [
        tokenizer.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for token_id in token_ids
    ]


def infer_kind(text: str, role: str | None) -> str:
    stripped = text.strip()
    if stripped in {IM_START, IM_END}:
        return "boundary"
    if stripped in KNOWN_ROLES:
        return "role"
    if "<tool_call>" in text or "</tool_call>" in text:
        return "tool-call"
    if "<tool_response>" in text or "</tool_response>" in text:
        return "tool-response"
    if "<think>" in text or "</think>" in text:
        return "reasoning"
    if role == "tool":
        return "tool-response"
    return "content"


def build_trace(token_ids: list[int], model_dir: str | Path | None = None, token_texts: list[str] | None = None) -> TokenTrace:
    """Build a decoded trace from token IDs and tokenizer text pieces."""

    if token_texts is None:
        if model_dir is None:
            raise ValueError("model_dir is required when token_texts are not provided.")
        token_texts = decode_token_texts(token_ids, model_dir)
    if len(token_ids) != len(token_texts):
        raise ValueError("token_ids and token_texts must have the same length.")

    tokens: list[TokenRecord] = []
    messages: list[TraceMessage] = []
    current_role: str | None = None
    current_message_start: int | None = None
    role_capture_start: int | None = None
    role_buffer = ""
    offset = 0

    def close_message(end_token: int) -> None:
        nonlocal current_role, current_message_start
        if current_role is not None and current_message_start is not None:
            text = "".join(token.text for token in tokens[current_message_start:end_token])
            messages.append(
                TraceMessage(
                    role=current_role,
                    start_token=current_message_start,
                    end_token=end_token,
                    text=text,
                )
            )
        current_role = None
        current_message_start = None

    for index, (token_id, text) in enumerate(zip(token_ids, token_texts, strict=True)):
        if text == IM_START:
            close_message(index)
            role_capture_start = index + 1
            role_buffer = ""
            role = None
        elif text == IM_END:
            role = current_role
        elif role_capture_start is not None:
            role_buffer += text
            if "\n" in role_buffer:
                current_role = role_buffer.split("\n", 1)[0].strip() or "unknown"
                current_message_start = role_capture_start
                role_capture_start = None
            role = current_role
        else:
            role = current_role

        kind = infer_kind(text, role)
        tokens.append(
            TokenRecord(
                index=index,
                id=int(token_id),
                text=text,
                role=role,
                kind=kind,
                start=offset,
                end=offset + len(text),
            )
        )
        offset += len(text)
        if text == IM_END:
            close_message(index + 1)

    close_message(len(tokens))
    return TokenTrace(tokens=tokens, model_path=str(model_dir) if model_dir else None, messages=messages)


def trace_with_importance(trace: TokenTrace, importance: ImportanceSet) -> TokenTrace:
    return TokenTrace(
        tokens=trace.tokens,
        model_path=trace.model_path,
        messages=trace.messages,
        importances=[*trace.importances, importance],
        metadata=trace.metadata,
    )


def load_or_decode_trace(path: str | Path, model_dir: str | Path | None = None) -> TokenTrace:
    trace = load_trace(path)
    if trace is not None and all(token.text for token in trace.tokens):
        return trace
    token_ids = load_token_ids(path)
    return build_trace(token_ids, model_dir=model_dir)
