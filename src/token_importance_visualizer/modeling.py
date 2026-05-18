"""Local model discovery and generation adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_importance_visualizer.schemas import GenerationResult


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_models_dir() -> Path:
    return repo_root() / "models"


def discover_models(models_dir: str | Path | None = None) -> list[Path]:
    """Return local model directories that look like Hugging Face checkpoints."""

    root = Path(models_dir) if models_dir else default_models_dir()
    if not root.exists():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and (path / "config.json").exists())


@dataclass
class HuggingFaceGenerator:
    """Text generation adapter for a model directory in ``models/``."""

    model_dir: str | Path
    device: str | None = None
    trust_remote_code: bool = True

    def __post_init__(self) -> None:
        self.model_dir = Path(self.model_dir)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install generation extras first: uv sync --extra generation"
            ) from exc

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            trust_remote_code=self.trust_remote_code,
        )
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            torch_dtype=dtype,
            trust_remote_code=self.trust_remote_code,
        )
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode_prompt(self, prompt: str) -> dict[str, Any]:
        if hasattr(self.tokenizer, "apply_chat_template"):
            input_ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
            return {"input_ids": input_ids.to(self.device)}
        encoded = self.tokenizer(prompt, return_tensors="pt")
        return {key: value.to(self.device) for key, value in encoded.items()}

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> GenerationResult:
        encoded = self.encode_prompt(prompt)
        input_length = encoded["input_ids"].shape[-1]
        with self._torch.no_grad():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )[0]
        generated_ids = output_ids[input_length:]
        token_ids = [int(token_id) for token_id in generated_ids.tolist()]
        tokens = [
            self.tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            for token_id in token_ids
        ]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return GenerationResult(
            prompt=prompt,
            text=text,
            tokens=tokens,
            token_ids=token_ids,
            model_path=str(self.model_dir),
        )
