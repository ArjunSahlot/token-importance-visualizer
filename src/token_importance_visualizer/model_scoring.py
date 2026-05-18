"""Model-aware token importance algorithms for decoded token traces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_importance_visualizer.schemas import ImportanceSet, TokenTrace
from token_importance_visualizer.text import normalize_scores

MODEL_AWARE_ALGORITHMS = ("attention-flow", "surprisal", "attention-surprisal")


@dataclass
class ModelScoringRuntime:
    """Lazy local model runtime used by token-level scoring algorithms."""

    model_dir: str | Path
    device: str | None = None
    trust_remote_code: bool = True

    def __post_init__(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError("Install generation extras first: uv sync --extra generation") from exc

        self._torch = torch
        self.model_dir = Path(self.model_dir)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_available() else torch.float32
        model_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "trust_remote_code": self.trust_remote_code,
        }
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_dir,
                attn_implementation="eager",
                **model_kwargs,
            )
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, **model_kwargs)
        self.model.to(self.device)
        self.model.eval()

    def forward_window(self, token_ids: list[int], *, output_attentions: bool):
        tensor = self._torch.tensor([token_ids], dtype=self._torch.long, device=self.device)
        with self._torch.no_grad():
            return self.model(
                input_ids=tensor,
                use_cache=False,
                output_attentions=output_attentions,
                output_hidden_states=False,
            )


def list_model_algorithms() -> list[str]:
    return list(MODEL_AWARE_ALGORITHMS)


def _window_starts(length: int, window_size: int, stride: int) -> list[int]:
    if length <= window_size:
        return [0]
    starts = list(range(0, max(length - window_size + 1, 1), stride))
    final_start = max(0, length - window_size)
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _normalized_importance(raw_scores: list[float]) -> list[float]:
    return normalize_scores(raw_scores)


def _surprisal_scores(runtime: ModelScoringRuntime, token_ids: list[int], window_size: int, stride: int) -> list[float]:
    torch = runtime._torch
    totals = [0.0 for _ in token_ids]
    counts = [0 for _ in token_ids]

    for start in _window_starts(len(token_ids), window_size, stride):
        end = min(len(token_ids), start + window_size)
        local_ids = token_ids[start:end]
        if len(local_ids) < 2:
            continue
        outputs = runtime.forward_window(local_ids, output_attentions=False)
        log_probs = torch.log_softmax(outputs.logits[:, :-1, :].detach().float(), dim=-1)
        target_ids = torch.tensor(local_ids[1:], dtype=torch.long, device=runtime.device)
        nll = -log_probs[0, torch.arange(len(local_ids) - 1, device=runtime.device), target_ids]
        for local_index, value in enumerate(nll.detach().cpu().tolist(), start=1):
            totals[start + local_index] += float(value)
            counts[start + local_index] += 1

    return [total / count if count else 0.0 for total, count in zip(totals, counts, strict=True)]


def _attention_flow_scores(runtime: ModelScoringRuntime, token_ids: list[int], window_size: int, stride: int) -> list[float]:
    torch = runtime._torch
    totals = [0.0 for _ in token_ids]
    counts = [0 for _ in token_ids]
    attention_layers_seen = 0

    for start in _window_starts(len(token_ids), window_size, stride):
        end = min(len(token_ids), start + window_size)
        local_ids = token_ids[start:end]
        if len(local_ids) < 2:
            continue
        outputs = runtime.forward_window(local_ids, output_attentions=True)
        attentions = getattr(outputs, "attentions", None) or []
        layer_scores = []
        for attention in attentions:
            if attention is None:
                continue
            if isinstance(attention, (tuple, list)):
                attention = next((item for item in attention if item is not None), None)
            if attention is None:
                continue
            # [batch, heads, query, key] -> [query, key]
            mean_attention = attention[0].detach().float().mean(dim=0)
            length = mean_attention.shape[-1]
            future_only = torch.tril(mean_attention, diagonal=-1)
            future_mass = future_only.sum(dim=0)
            future_counts = torch.arange(length - 1, -1, -1, device=runtime.device).float().clamp(min=1.0)
            layer_scores.append((future_mass / future_counts).detach().cpu())
            attention_layers_seen += 1
        if not layer_scores:
            continue
        local_scores = torch.stack(layer_scores).mean(dim=0).tolist()
        for local_index, value in enumerate(local_scores):
            totals[start + local_index] += float(value)
            counts[start + local_index] += 1

    if attention_layers_seen == 0:
        raise RuntimeError(
            "No attention tensors were returned by the model. Try a model/configuration that supports output_attentions."
        )
    return [total / count if count else 0.0 for total, count in zip(totals, counts, strict=True)]


def score_trace(
    trace: TokenTrace,
    *,
    model_dir: str | Path,
    algorithm: str = "attention-surprisal",
    window_size: int = 1024,
    stride: int = 768,
    device: str | None = None,
) -> ImportanceSet:
    """Score every token in a trace with a model-aware algorithm."""

    if algorithm not in MODEL_AWARE_ALGORITHMS:
        available = ", ".join(MODEL_AWARE_ALGORITHMS)
        raise ValueError(f"Unknown model-aware algorithm '{algorithm}'. Available: {available}")
    if window_size < 32:
        raise ValueError("window_size must be at least 32 tokens.")
    if stride < 1:
        raise ValueError("stride must be positive.")

    runtime = ModelScoringRuntime(model_dir=model_dir, device=device)
    token_ids = trace.token_ids
    metadata = {
        "model_path": str(model_dir),
        "window_size": window_size,
        "stride": stride,
        "token_count": len(token_ids),
    }

    if algorithm == "surprisal":
        raw_scores = _surprisal_scores(runtime, token_ids, window_size, stride)
    elif algorithm == "attention-flow":
        raw_scores = _attention_flow_scores(runtime, token_ids, window_size, stride)
    else:
        attention = _attention_flow_scores(runtime, token_ids, window_size, stride)
        surprisal = _surprisal_scores(runtime, token_ids, window_size, stride)
        attention_norm = _normalized_importance(attention)
        surprisal_norm = _normalized_importance(surprisal)
        raw_scores = [
            (0.68 * attn) + (0.32 * surprise)
            for attn, surprise in zip(attention_norm, surprisal_norm, strict=True)
        ]
        metadata["blend"] = {"attention-flow": 0.68, "surprisal": 0.32}

    return ImportanceSet(
        label=algorithm.replace("-", " ").title(),
        algorithm=algorithm,
        raw_scores=raw_scores,
        scores=_normalized_importance(raw_scores),
        metadata=metadata,
    )
