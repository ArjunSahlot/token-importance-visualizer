"""Agent-style trace generation for token attribution experiments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from token_importance_visualizer.agent_tools import LocalToolHarness, tool_prompt
from token_importance_visualizer.model_scoring import score_trace
from token_importance_visualizer.schemas import TokenTrace
from token_importance_visualizer.trace import build_trace, trace_with_importance

SYSTEM_PROMPT = """You are a helpful coding assistant. You have access to tools that let you read files, write files, search code, and run shell commands. Use them to help the user with their coding tasks. Think step by step.

You have access to tools. When you need to call a tool, emit exactly one JSON object inside a <tool_call> block:
<tool_call>
{"name": "list_directory", "arguments": {"path": "."}}
</tool_call>

The JSON object must have:
- "name": the tool name.
- "arguments": an object containing the tool arguments. Use {} when there are no arguments.

Available tools:
{tools}"""

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class AgentTurn:
    role: str
    content: str


@dataclass
class AgentRun:
    transcript: str
    trace: TokenTrace
    turns: list[AgentTurn] = field(default_factory=list)


class AgentTraceGenerator:
    """Generate coding-agent transcripts and export tokenizer-level traces."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        workspace: str | Path = ".",
        device: str | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install generation extras first: uv sync --extra generation") from exc

        self.model_dir = Path(model_dir)
        self.workspace = Path(workspace).resolve()
        self.tools = LocalToolHarness(self.workspace)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=trust_remote_code)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
        self.model.to(self.device)
        self.model.eval()

    def build_system_prompt(self) -> str:
        return SYSTEM_PROMPT.replace("{tools}", tool_prompt())

    def generate(
        self,
        user_prompt: str,
        *,
        max_rounds: int = 4,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> AgentRun:
        transcript = (
            f"<|im_start|>system\n{self.build_system_prompt()}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        )
        turns = [AgentTurn(role="user", content=user_prompt)]

        for _ in range(max_rounds):
            transcript += "<|im_start|>assistant\n"
            assistant_text = self._generate_assistant(
                transcript,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            if "<|im_end|>" not in assistant_text:
                assistant_text = assistant_text.rstrip() + "<|im_end|>\n"
            else:
                assistant_text = assistant_text.split("<|im_end|>", 1)[0] + "<|im_end|>\n"
            transcript += assistant_text
            visible_assistant = assistant_text.replace("<|im_end|>", "").strip()
            turns.append(AgentTurn(role="assistant", content=visible_assistant))

            tool_call = self.parse_tool_call(assistant_text)
            if tool_call is None:
                break
            result = self.tools.execute(tool_call["name"], tool_call.get("arguments") or {})
            turns.append(AgentTurn(role="tool", content=result))
            transcript += (
                "<|im_start|>user\n"
                "<tool_response>\n"
                f"{result}\n"
                "</tool_response><|im_end|>\n"
            )

        token_ids = self.tokenizer.encode(transcript, add_special_tokens=False)
        token_texts = [
            self.tokenizer.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            for token_id in token_ids
        ]
        trace = build_trace(token_ids, model_dir=self.model_dir, token_texts=token_texts)
        trace.metadata.update({"workspace": str(self.workspace), "generator": "agent-tui"})
        return AgentRun(transcript=transcript, trace=trace, turns=turns)

    def score_run(
        self,
        run: AgentRun,
        *,
        algorithm: str = "attention-surprisal",
        window_size: int = 1024,
        stride: int = 768,
    ) -> TokenTrace:
        importance = score_trace(
            run.trace,
            model_dir=self.model_dir,
            algorithm=algorithm,
            window_size=window_size,
            stride=stride,
            device=self.device,
        )
        return trace_with_importance(run.trace, importance)

    def parse_tool_call(self, text: str) -> dict[str, object] | None:
        match = TOOL_CALL_RE.search(text)
        if not match:
            return None
        payload = json.loads(match.group(1))
        if "arguments" not in payload or payload["arguments"] is None:
            payload["arguments"] = {}
        if not isinstance(payload.get("arguments"), dict):
            raise ValueError("tool_call.arguments must be an object.")
        return payload

    def _generate_assistant(self, transcript: str, *, max_new_tokens: int, temperature: float, top_p: float) -> str:
        encoded = self.tokenizer(transcript, return_tensors="pt", add_special_tokens=False)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        input_length = encoded["input_ids"].shape[-1]
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )[0]
        generated_ids = output_ids[input_length:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
