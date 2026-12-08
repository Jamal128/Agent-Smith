"""Model and provider configuration registry for Agent Smith.

Loads and validates ``models_config.json``, enabling short model aliases,
benchmark-specific defaults, and cross-provider fallback chains while
remaining 100% compatible with explicit ``--model-name`` / ``--provider-url``
CLI overrides used by the evaluation harness.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

_DEFAULT_MODELS_CONFIG_PATH = Path(__file__).resolve().parent.parent / "models_config.json"


class ModelSpec(BaseModel):
    """Configuration metadata for a single free-tier LLM model."""

    provider: str = Field(..., description="Human-readable provider name (e.g., 'Groq', 'OpenRouter')")
    provider_url: str = Field(..., description="OpenAI-compatible base API URL")
    model_name: str = Field(..., description="Exact model identifier expected by the provider API")
    env_var: str = Field(..., description="Primary environment variable holding API key(s)")
    is_reasoning: bool = Field(
        default=False,
        description="Whether the model emits hidden thinking tokens counted against output limits",
    )
    max_tokens_per_step: Optional[int] = Field(
        default=None,
        description="Optional per-step output token cap to preserve cumulative budget",
    )
    recommended_benchmarks: List[str] = Field(
        default_factory=lambda: ["mbpp", "swebench"],
        description="Benchmarks where this model fits the token/latency profile",
    )
    notes: str = Field(default="", description="Operational notes on latency, quotas, or behavior")


class ModelsConfig(BaseModel):
    """Top-level registry of configured models, benchmark defaults, and fallback order."""

    default_mbpp: str = Field(..., description="Default model alias for MBPP tasks")
    default_swebench: str = Field(..., description="Default model alias for SWE-bench tasks")
    fallback_order: List[str] = Field(
        default_factory=list,
        description="Ordered list of model aliases tried when cross-provider fallback is enabled",
    )
    models: Dict[str, ModelSpec] = Field(
        default_factory=dict, description="Mapping from short alias to ModelSpec"
    )


@dataclass(frozen=True)
class ResolvedModelTarget:
    """Concrete endpoint and model parameters ready to instantiate :class:`LLMClient`."""

    alias: str
    provider_url: str
    model_name: str
    max_tokens_per_step: Optional[int] = None


def load_models_config(path: str | Path | None = None) -> ModelsConfig:
    """Load and validate :class:`ModelsConfig` from JSON."""
    target_path = Path(path) if path is not None else _DEFAULT_MODELS_CONFIG_PATH
    raw = json.loads(target_path.read_text(encoding="utf-8"))
    return ModelsConfig.model_validate(raw)


def resolve_model_candidates(
    benchmark: str,
    model_name: Optional[str] = None,
    provider_url: Optional[str] = None,
    model_alias: Optional[str] = None,
    models_config_path: str | Path | None = None,
    enable_fallback: bool = False,
) -> List[ResolvedModelTarget]:
    """Resolve one or more concrete ``(provider_url, model_name)`` targets for an agent run.

    Resolution priority:
    1. Explicit ``model_name`` + ``provider_url`` pair (standard moulinette CLI mode).
    2. Explicit ``model_alias`` looked up in ``models_config.json``.
    3. Benchmark default (``default_mbpp`` or ``default_swebench``) from ``models_config.json``.
    """
    if bool(model_name) != bool(provider_url):
        raise ValueError("Provide both '--model-name' and '--provider-url', or use '--model <alias>'.")

    if model_name and provider_url:
        primary = ResolvedModelTarget(
            alias=model_name,
            provider_url=provider_url,
            model_name=model_name,
            max_tokens_per_step=None,
        )
        if not enable_fallback:
            return [primary]

        cfg = load_models_config(models_config_path)
        candidates = [primary]
        for fb_alias in cfg.fallback_order:
            spec = cfg.models.get(fb_alias)
            if spec and (spec.provider_url != provider_url or spec.model_name != model_name):
                candidates.append(
                    ResolvedModelTarget(
                        alias=fb_alias,
                        provider_url=spec.provider_url,
                        model_name=spec.model_name,
                        max_tokens_per_step=spec.max_tokens_per_step,
                    )
                )
        return candidates

    cfg = load_models_config(models_config_path)
    chosen_alias = model_alias or (
        cfg.default_mbpp if benchmark == "mbpp" else cfg.default_swebench
    )
    if chosen_alias not in cfg.models:
        available = ", ".join(sorted(cfg.models.keys()))
        raise ValueError(f"Unknown model alias '{chosen_alias}'. Available aliases: [{available}]")

    ordered_aliases = [chosen_alias]
    if enable_fallback:
        for fb_alias in cfg.fallback_order:
            if fb_alias in cfg.models and fb_alias not in ordered_aliases:
                ordered_aliases.append(fb_alias)

    return [
        ResolvedModelTarget(
            alias=alias,
            provider_url=cfg.models[alias].provider_url,
            model_name=cfg.models[alias].model_name,
            max_tokens_per_step=cfg.models[alias].max_tokens_per_step,
        )
        for alias in ordered_aliases
    ]
