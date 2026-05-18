"""Algorithm registry used by the CLI and pipeline."""

from __future__ import annotations

from token_importance_visualizer.algorithms.base import ImportanceAlgorithm
from token_importance_visualizer.algorithms.lexical import LexicalSalience
from token_importance_visualizer.algorithms.logprob import LogprobSurprise

ALGORITHMS: dict[str, type[ImportanceAlgorithm]] = {
    LexicalSalience.name: LexicalSalience,
    LogprobSurprise.name: LogprobSurprise,
}


def list_algorithms() -> list[str]:
    return sorted(ALGORITHMS)


def create_algorithm(name: str) -> ImportanceAlgorithm:
    try:
        return ALGORITHMS[name]()
    except KeyError as exc:
        available = ", ".join(list_algorithms())
        raise ValueError(f"Unknown algorithm '{name}'. Available: {available}") from exc
