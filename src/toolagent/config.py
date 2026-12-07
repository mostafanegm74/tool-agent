"""Settings from environment variables."""

from __future__ import annotations

import os

from .llm import ClaudePlanner, OfflinePlanner, Planner


def max_steps() -> int:
    return int(os.getenv("TOOLAGENT_MAX_STEPS", "6"))


def model() -> str:
    return os.getenv("TOOLAGENT_MODEL", "claude-sonnet-4-5")


def build_planner() -> Planner:
    """Claude when a key is set and the SDK is installed, otherwise the offline planner."""
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return ClaudePlanner(model())
        except ImportError:
            pass
    return OfflinePlanner()
