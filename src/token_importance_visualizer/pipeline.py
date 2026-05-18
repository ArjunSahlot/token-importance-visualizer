"""High-level orchestration for token importance runs."""

from __future__ import annotations

from pathlib import Path

from token_importance_visualizer.algorithms import ImportanceContext, create_algorithm
from token_importance_visualizer.modeling import HuggingFaceGenerator
from token_importance_visualizer.schemas import ImportanceRun
from token_importance_visualizer.text import load_thread, segment_text


class ImportancePipeline:
    """Generate text and score token importance with swappable algorithms."""

    def __init__(self, algorithm: str = "lexical-salience") -> None:
        self.algorithm = create_algorithm(algorithm)

    def score_text(self, text: str, *, label: str | None = None) -> ImportanceRun:
        tokens = segment_text(text)
        scored = self.algorithm.score(text, tokens, ImportanceContext())
        return ImportanceRun(
            label=label or self.algorithm.label,
            tokens=scored,
            algorithm=self.algorithm.name,
        )

    def score_thread(self, path: str | Path, *, label: str | None = None) -> ImportanceRun:
        thread = load_thread(path)
        return self.score_text(thread.to_text(), label=label)

    def generate_and_score(
        self,
        *,
        model_dir: str | Path,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        label: str | None = None,
    ) -> ImportanceRun:
        generator = HuggingFaceGenerator(model_dir)
        generated = generator.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        text = generated.text
        tokens = segment_text(text)
        scored = self.algorithm.score(
            text,
            tokens,
            ImportanceContext(prompt=prompt, generated=generated, generator=generator),
        )
        return ImportanceRun(
            label=label or self.algorithm.label,
            tokens=scored,
            algorithm=self.algorithm.name,
            model_path=generated.model_path,
            metadata={"prompt": prompt, "generated_text": generated.text},
        )
