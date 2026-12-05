"""Closed-loop ``llama-bench`` auto-tuner and hardware-fingerprinted profile DB."""

from __future__ import annotations

from hannibal.autotune.models import TrialConfig, TrialResult, TunedProfile
from hannibal.autotune.store import ProfileStore
from hannibal.autotune.tuner import autotune, generate_trials, rank_trials

__all__ = [
    "ProfileStore",
    "TrialConfig",
    "TrialResult",
    "TunedProfile",
    "autotune",
    "generate_trials",
    "rank_trials",
]
