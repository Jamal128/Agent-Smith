"""Configuration loader for the execution sandbox."""

from __future__ import annotations

import json
from pathlib import Path

from core.schemas import SandboxConfig


def load_config(path: str | Path | None = None) -> SandboxConfig:
    """Load and validate a :class:`SandboxConfig` from a JSON file.

    Args:
        path: Optional filesystem path to a JSON configuration file. When
            ``None``, returns the default :class:`SandboxConfig`.

    Returns:
        A validated :class:`SandboxConfig` instance.

    Raises:
        OSError: If the configuration file cannot be read.
        ValueError: If the JSON syntax or Pydantic field validation fails.
    """
    if path is None:
        return SandboxConfig()
    raw_text = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw_text)
    return SandboxConfig.model_validate(data)


__all__ = ["SandboxConfig", "load_config"]
