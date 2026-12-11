"""Background ingestion runner for the Streamlit UI."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from src.data import AtgApiClient, IngestionSummary, RaceDataStore, RawJsonCache, ingest_date_range

IngestStatus = Literal["idle", "running", "completed", "cancelled", "failed"]


@dataclass(frozen=True)
class IngestSnapshot:
    """Thread-safe snapshot of the current background ingestion job."""

    status: IngestStatus
    data_dir: Path | None = None
    start_date: date | None = None
    end_date: date | None = None
    days_done: int = 0
    total_days: int = 0
    current_day: date | None = None
    initial_races_stored: int = 0
    initial_starts_stored: int = 0
    total_races_stored: int = 0
    total_starts_stored: int = 0
    summary: IngestionSummary | None = None
    error: str | None = None

    @property
    def races_added(self) -> int:
        return max(0, self.total_races_stored - self.initial_races_stored)

    @property
    def starts_added(self) -> int:
        return max(0, self.total_starts_stored - self.initial_starts_stored)


class BackgroundIngestManager:
    """Manage a single background historical ingestion job across UI reruns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = IngestSnapshot(status="idle")

    def snapshot(self) -> IngestSnapshot:
        """Return the latest job state."""
        with self._lock:
            return self._snapshot

    def start(
        self,
        data_dir: Path,
        start_date: date,
        end_date: date,
        *,
        include_all_trot_races: bool = True,
        initial_races_stored: int = 0,
        initial_starts_stored: int = 0,
    ) -> bool:
        """Start a background ingestion job if none is currently running."""
        with self._lock:
            if self._snapshot.status == "running":
                return False
            self._stop_event.clear()
            total_days = max(0, (end_date - start_date).days + 1)
            self._snapshot = IngestSnapshot(
                status="running",
                data_dir=data_dir,
                start_date=start_date,
                end_date=end_date,
                days_done=0,
                total_days=total_days,
                current_day=start_date,
                initial_races_stored=initial_races_stored,
                initial_starts_stored=initial_starts_stored,
                total_races_stored=initial_races_stored,
                total_starts_stored=initial_starts_stored,
            )

        thread = threading.Thread(
            target=self._run_job,
            args=(
                data_dir,
                start_date,
                end_date,
                include_all_trot_races,
                initial_races_stored,
                initial_starts_stored,
            ),
            daemon=True,
            name="trottingmind-ingest",
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return True

    def cancel(self) -> None:
        """Request cancellation of the currently running ingestion job."""
        self._stop_event.set()

    def _run_job(
        self,
        data_dir: Path,
        start_date: date,
        end_date: date,
        include_all_trot_races: bool,
        initial_races_stored: int,
        initial_starts_stored: int,
    ) -> None:
        store = RaceDataStore(data_dir / "processed")
        cache = RawJsonCache(data_dir / "raw")

        def on_progress(
            day_idx: int,
            total_days: int,
            day: date,
            races_stored: int,
            starts_stored: int,
        ) -> None:
            with self._lock:
                self._snapshot = IngestSnapshot(
                    status="running",
                    data_dir=data_dir,
                    start_date=start_date,
                    end_date=end_date,
                    days_done=day_idx,
                    total_days=total_days,
                    current_day=day,
                    initial_races_stored=initial_races_stored,
                    initial_starts_stored=initial_starts_stored,
                    total_races_stored=races_stored,
                    total_starts_stored=starts_stored,
                )

        try:
            with AtgApiClient(cache=cache) as client:
                summary = ingest_date_range(
                    start_date,
                    end_date,
                    client=client,
                    store=store,
                    include_all_trot_races=include_all_trot_races,
                    on_progress=on_progress,
                    should_stop=self._stop_event.is_set,
                )
            final_status: IngestStatus = "cancelled" if self._stop_event.is_set() else "completed"
            with self._lock:
                self._snapshot = IngestSnapshot(
                    status=final_status,
                    data_dir=data_dir,
                    start_date=start_date,
                    end_date=end_date,
                    days_done=summary.days_processed,
                    total_days=max(0, (end_date - start_date).days + 1),
                    current_day=self._snapshot.current_day,
                    initial_races_stored=initial_races_stored,
                    initial_starts_stored=initial_starts_stored,
                    total_races_stored=summary.total_races_stored,
                    total_starts_stored=summary.total_starts_stored,
                    summary=summary,
                )
        except Exception as exc:
            with self._lock:
                self._snapshot = IngestSnapshot(
                    status="failed",
                    data_dir=data_dir,
                    start_date=start_date,
                    end_date=end_date,
                    days_done=self._snapshot.days_done,
                    total_days=self._snapshot.total_days,
                    current_day=self._snapshot.current_day,
                    initial_races_stored=initial_races_stored,
                    initial_starts_stored=initial_starts_stored,
                    total_races_stored=self._snapshot.total_races_stored,
                    total_starts_stored=self._snapshot.total_starts_stored,
                    error=str(exc),
                )
