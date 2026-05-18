"""Protocol for swappable token importance algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from token_importance_visualizer.schemas import GenerationResult, TokenScore


@dataclass
class ImportanceContext:
    """Optional context made available to model-aware algorithms."""

    prompt: str | None = None
    generated: GenerationResult | None = None
    generator: object | None = None


class ImportanceAlgorithm(Protocol):
    name: str
    label: str
    requires_model: bool

    def score(self, text: str, tokens: list[TokenScore], context: ImportanceContext) -> list[TokenScore]:
        """Return token scores for the supplied text and token sequence."""
