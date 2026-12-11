"""Immutable raw JSON cache and pre-race snapshot storage."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class RawJsonCache:
    """File-based cache for raw ATG API JSON payloads.

    Historical payloads are stored deterministically by resource type and ID.
    Upcoming pre-race payloads can be stored as timestamped snapshots for
    leakage-free evaluation.
    """

    def __init__(self, root_dir: Path = Path("data/raw")) -> None:
        self.root_dir = root_dir

    def calendar_path(self, day: date) -> Path:
        return self.root_dir / "calendar" / f"{day.isoformat()}.json"

    def game_path(self, game_id: str) -> Path:
        return self.root_dir / "games" / f"{_sanitize_id(game_id)}.json"

    def race_path(self, race_id: str) -> Path:
        return self.root_dir / "races" / f"{_sanitize_id(race_id)}.json"

    def snapshot_path(self, game_id: str, snapshot_time: datetime | None = None) -> Path:
        ts = snapshot_time or datetime.now(tz=UTC)
        stamp = ts.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        return self.root_dir / "snapshots" / _sanitize_id(game_id) / f"{stamp}.json"

    def load(self, path: Path) -> dict[str, Any] | None:
        """Load cached JSON payload if it exists, otherwise return ``None``."""
        if not path.exists():
            return None
        logger.debug("Cache hit: %s", path)
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, path: Path, payload: dict[str, Any], *, overwrite: bool = False) -> Path:
        """Persist JSON payload atomically; skip if already present unless ``overwrite=True``."""
        if path.exists() and not overwrite:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(path)
        logger.debug("Saved raw JSON: %s", path)
        return path


def _sanitize_id(resource_id: str) -> str:
    """Keep cache filenames safe across filesystems."""
    return resource_id.replace("/", "_").replace("\\", "_").replace(":", "_")
