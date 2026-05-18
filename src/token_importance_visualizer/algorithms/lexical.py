"""A lightweight lexical salience baseline."""

from __future__ import annotations

import math
import re

from token_importance_visualizer.algorithms.base import ImportanceContext
from token_importance_visualizer.schemas import TokenScore
from token_importance_visualizer.text import apply_scores


class LexicalSalience:
    """Score tokens from visible lexical cues without loading a model."""

    name = "lexical-salience"
    label = "Lexical salience"
    requires_model = False

    def score(self, text: str, tokens: list[TokenScore], context: ImportanceContext) -> list[TokenScore]:
        del text, context
        raw_scores: list[float] = []
        for token in tokens:
            stripped = token.token.strip()
            alpha = re.sub(r"[^A-Za-z0-9]", "", stripped)
            length_signal = min(len(alpha) / 12, 1.0)
            case_signal = 0.18 if alpha and alpha[:1].isupper() else 0.0
            number_signal = 0.25 if any(character.isdigit() for character in stripped) else 0.0
            punctuation_signal = 0.16 if re.search(r"[!?;:]", stripped) else 0.0
            rarity_signal = 0.15 * math.log1p(max(len(set(alpha.lower())) - 3, 0)) if alpha else 0.0
            raw_scores.append(length_signal + case_signal + number_signal + punctuation_signal + rarity_signal)
        return apply_scores(tokens, raw_scores)
