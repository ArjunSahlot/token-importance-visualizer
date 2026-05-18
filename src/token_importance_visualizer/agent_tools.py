"""Small local tool harness used by the agent trace generator."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Path to the file to read"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file, creating directories as needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and directories at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path to list (default: current directory)",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command and return its output. Use for git, build tools, tests, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute"},
                    "cwd": {"type": "string", "description": "Working directory (optional, defaults to project root)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for a pattern in files using ripgrep. Returns matching lines with file paths and line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for"},
                    "path": {"type": "string", "description": "Directory or file to search in (default: project root)"},
                    "glob": {"type": "string", "description": "File glob filter, e.g. '*.py' or '*.ts'"},
                },
                "required": ["pattern"],
            },
        },
    },
]


def tool_prompt() -> str:
    return json.dumps(TOOL_DEFINITIONS, indent=2)


@dataclass
class LocalToolHarness:
    """Execute a tiny coding-agent tool set inside a workspace root."""

    root: str | Path = "."
    max_output_chars: int = 12_000

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()

    def resolve_path(self, value: str | None) -> Path:
        raw = Path(value or ".")
        path = raw if raw.is_absolute() else self.root / raw
        resolved = path.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise ValueError(f"Path escapes workspace root: {value}")
        return resolved

    def execute(self, name: str, arguments: dict[str, object] | None = None) -> str:
        arguments = arguments or {}
        try:
            if name == "read_file":
                return self.read_file(str(arguments["path"]))
            if name == "write_file":
                return self.write_file(str(arguments["path"]), str(arguments["content"]))
            if name == "list_directory":
                return self.list_directory(str(arguments.get("path") or "."))
            if name == "run_command":
                return self.run_command(str(arguments["command"]), str(arguments.get("cwd") or "."))
            if name == "search_files":
                return self.search_files(
                    str(arguments["pattern"]),
                    str(arguments.get("path") or "."),
                    str(arguments.get("glob") or ""),
                )
            return f"Unknown tool: {name}"
        except Exception as exc:  # noqa: BLE001 - tool responses should report failures as text
            return f"{type(exc).__name__}: {exc}"

    def read_file(self, path: str) -> str:
        return self._trim(self.resolve_path(path).read_text(encoding="utf-8", errors="replace"))

    def write_file(self, path: str, content: str) -> str:
        target = self.resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {target.relative_to(self.root)} ({len(content.encode('utf-8')):,} bytes)"

    def list_directory(self, path: str) -> str:
        target = self.resolve_path(path)
        rows = []
        for child in sorted(target.iterdir(), key=lambda item: (item.is_file(), item.name.lower())):
            prefix = "d" if child.is_dir() else "f"
            size = "" if child.is_dir() else f" ({child.stat().st_size:,} bytes)"
            rows.append(f"{prefix} {child.name}{size}")
        return self._trim("\n".join(rows))

    def run_command(self, command: str, cwd: str) -> str:
        completed = subprocess.run(
            command,
            cwd=self.resolve_path(cwd),
            shell=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        return self._trim(completed.stdout or f"Command exited with {completed.returncode}")

    def search_files(self, pattern: str, path: str, glob: str) -> str:
        command = ["rg", "--line-number", "--no-heading", pattern, str(self.resolve_path(path))]
        if glob:
            command[1:1] = ["--glob", glob]
        completed = subprocess.run(
            command,
            cwd=self.root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        )
        return self._trim(completed.stdout or "No matches")

    def _trim(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        omitted = len(text) - self.max_output_chars
        return f"{text[:self.max_output_chars]}\n... [{omitted:,} characters omitted]"
