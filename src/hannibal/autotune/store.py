"""Hardware-fingerprinted ``profiles.json`` persistence."""

from __future__ import annotations

import json
from pathlib import Path

from hannibal.autotune.models import TunedProfile
from hannibal.paths import get_data_dir


class ProfileStore:
    """JSON-backed store for hardware-fingerprinted auto-tune profiles."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (get_data_dir() / "profiles.json")

    @staticmethod
    def _key(fingerprint: str, model_id: str, ctx: int, workload: str) -> str:
        return f"{fingerprint}|{model_id}|{ctx}|{workload}"

    def _load_raw(self) -> dict[str, dict]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _save_raw(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def save(self, profile: TunedProfile) -> None:
        """Persist or update ``profile``."""
        data = self._load_raw()
        k = self._key(profile.fingerprint, profile.model_id, profile.ctx, profile.workload)
        data[k] = profile.model_dump()
        self._save_raw(data)

    def get(
        self, fingerprint: str, model_id: str, ctx: int, workload: str
    ) -> TunedProfile | None:
        """Retrieve a tuned profile by hardware fingerprint, model, ctx, and workload."""
        data = self._load_raw()
        raw = data.get(self._key(fingerprint, model_id, ctx, workload))
        if raw is None:
            return None
        return TunedProfile.model_validate(raw)

    def list_profiles(self, fingerprint: str | None = None) -> list[TunedProfile]:
        """List all stored profiles, optionally filtered by ``fingerprint``."""
        data = self._load_raw()
        out: list[TunedProfile] = []
        for raw in data.values():
            prof = TunedProfile.model_validate(raw)
            if fingerprint is None or prof.fingerprint == fingerprint:
                out.append(prof)
        out.sort(key=lambda p: p.timestamp, reverse=True)
        return out

    def delete(self, fingerprint: str, model_id: str, ctx: int, workload: str) -> bool:
        """Delete a stored profile; returns ``True`` if it existed."""
        data = self._load_raw()
        k = self._key(fingerprint, model_id, ctx, workload)
        if k not in data:
            return False
        del data[k]
        self._save_raw(data)
        return True
