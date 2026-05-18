"""Model-aware token scoring based on next-token surprise."""

from __future__ import annotations

from token_importance_visualizer.algorithms.base import ImportanceContext
from token_importance_visualizer.schemas import TokenScore
from token_importance_visualizer.text import apply_scores


class LogprobSurprise:
    """Score generated tokens by negative log probability under the model."""

    name = "logprob-surprise"
    label = "Logprob surprise"
    requires_model = True

    def score(self, text: str, tokens: list[TokenScore], context: ImportanceContext) -> list[TokenScore]:
        del text
        if context.generator is None or context.generated is None:
            raise ValueError("logprob-surprise requires a generator and a GenerationResult.")
        generator = context.generator
        torch = generator._torch
        encoded = generator.encode_prompt(context.generated.prompt)
        input_ids = encoded["input_ids"]
        generated_ids = torch.tensor(
            [context.generated.token_ids],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        if generated_ids.numel() == 0:
            return []
        full_ids = torch.cat([input_ids, generated_ids], dim=-1)
        with torch.no_grad():
            logits = generator.model(full_ids[:, :-1]).logits
            log_probs = torch.log_softmax(logits, dim=-1)

        start = input_ids.shape[-1] - 1
        raw_scores: list[float] = []
        for offset, token_id in enumerate(context.generated.token_ids):
            position = start + offset
            raw_scores.append(float(-log_probs[0, position, token_id].detach().cpu()))

        generated_tokens = [
            TokenScore(token=token, importance=0.0, index=index)
            for index, token in enumerate(context.generated.tokens)
        ]
        return apply_scores(generated_tokens or tokens, raw_scores)
