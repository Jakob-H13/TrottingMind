"""Pydantic schemas for ATG Racing Info API responses."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_FIRST_PRIZE_RE = re.compile(r"Pris:\s*([\d.]+)")
_MAX_MONEY_RE = re.compile(
    r"(?:högst|[-\u2013])\s*(\d{1,3}(?:\.\d{3})+|\d{4,})\s*kr",
    re.IGNORECASE,
)


class AtgBaseModel(BaseModel):
    """Base model ignoring unknown fields from the external ATG API."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class CalendarGame(AtgBaseModel):
    """Summary entry for a betting game in the daily calendar."""

    id: str
    status: str | None = None
    tracks: list[int] = Field(default_factory=list)
    races: list[str] = Field(default_factory=list)
    start_time: str | None = Field(default=None, alias="startTime")
    scheduled_start_time: str | None = Field(default=None, alias="scheduledStartTime")


class CalendarRace(AtgBaseModel):
    """Summary entry for a race on a track in the daily calendar."""

    id: str
    number: int
    status: str | None = None
    start_time: str | None = Field(default=None, alias="startTime")


class CalendarTrack(AtgBaseModel):
    """Track schedule entry in the daily calendar."""

    id: int
    name: str
    sport: str | None = None
    country_code: str | None = Field(default=None, alias="countryCode")
    start_time: str | None = Field(default=None, alias="startTime")
    biggest_game_type: str | None = Field(default=None, alias="biggestGameType")
    races: list[CalendarRace] = Field(default_factory=list)


class CalendarDayResponse(AtgBaseModel):
    """Response from ``/calendar/day/{date}``."""

    date: str
    tracks: list[CalendarTrack] = Field(default_factory=list)
    games: dict[str, list[CalendarGame]] = Field(default_factory=dict)


class TrackInfo(AtgBaseModel):
    """Track metadata attached to a race."""

    id: int
    name: str
    condition: str | None = None
    country_code: str | None = Field(default=None, alias="countryCode")
    sport_system_code: str | None = Field(default=None, alias="sportSystemCode")


class KmTime(AtgBaseModel):
    """Kilometer time reported either as minutes/seconds/tenths or a status code."""

    minutes: int | None = None
    seconds: int | None = None
    tenths: int | None = None
    code: str | None = None

    def to_seconds(self) -> float | None:
        """Convert structured kilometer time to seconds, or ``None`` if unavailable."""
        if self.minutes is None or self.seconds is None:
            return None
        tenths = self.tenths or 0
        return round(self.minutes * 60 + self.seconds + tenths / 10.0, 1)


class HorseRecord(AtgBaseModel):
    """Best recorded kilometer time for a horse."""

    code: str | None = None
    start_method: str | None = Field(default=None, alias="startMethod")
    distance: str | None = None
    time: KmTime | None = None


class PeriodStatistics(AtgBaseModel):
    """Pre-race starts, placings, and earnings for one year or a whole career.

    ATG reports ``earnings`` in öre; use :meth:`earnings_sek` for SEK.
    """

    starts: int | None = None
    earnings: int | None = None
    placement: dict[str, int] = Field(default_factory=dict)
    records: list[HorseRecord] = Field(default_factory=list)
    start_points: int | None = Field(default=None, alias="startPoints")

    def placed(self, position: int) -> int | None:
        """Return the number of finishes in ``position`` (1, 2, or 3) when reported."""
        return self.placement.get(str(position))

    def earnings_sek(self) -> int | None:
        return None if self.earnings is None else self.earnings // 100

    def best_record_seconds(
        self,
        *,
        start_method: str | None = None,
        distance: str | None = None,
    ) -> float | None:
        """Return the fastest record matching the optional start method and distance class."""
        times = [
            seconds
            for record in self.records
            if (start_method is None or record.start_method == start_method)
            and (distance is None or record.distance == distance)
            and record.time is not None
            and (seconds := record.time.to_seconds()) is not None
        ]
        return min(times) if times else None


class LastFiveStarts(AtgBaseModel):
    """Market summary of a horse's five most recent starts."""

    average_odds: int | None = Field(default=None, alias="averageOdds")


class HorseStatistics(AtgBaseModel):
    """Career and per-year statistics reported for a horse before the race."""

    years: dict[str, PeriodStatistics] = Field(default_factory=dict)
    life: PeriodStatistics | None = None
    last_five_starts: LastFiveStarts | None = Field(default=None, alias="lastFiveStarts")


class PersonStatistics(AtgBaseModel):
    """Per-year statistics reported for a driver or trainer before the race."""

    years: dict[str, PeriodStatistics] = Field(default_factory=dict)


class HomeTrack(AtgBaseModel):
    """Home track of a horse, driver, or trainer."""

    id: int | None = None
    name: str | None = None


class ShoeDetail(AtgBaseModel):
    """Front or back shoe configuration for a horse."""

    has_shoe: bool | None = Field(default=None, alias="hasShoe")
    changed: bool | None = None


class HorseShoes(AtgBaseModel):
    """Shoe status reported prior to race start."""

    reported: bool | None = None
    front: ShoeDetail | None = None
    back: ShoeDetail | None = None


class SulkyDetail(AtgBaseModel):
    """Sulky type or colour metadata."""

    code: str | None = None
    text: str | None = None
    eng_text: str | None = Field(default=None, alias="engText")
    changed: bool | None = None


class HorseSulky(AtgBaseModel):
    """Sulky configuration reported prior to race start."""

    reported: bool | None = None
    type: SulkyDetail | None = None
    colour: SulkyDetail | None = None


class PersonInfo(AtgBaseModel):
    """Driver or trainer metadata."""

    id: int | None = None
    first_name: str | None = Field(default=None, alias="firstName")
    last_name: str | None = Field(default=None, alias="lastName")
    short_name: str | None = Field(default=None, alias="shortName")
    license: str | None = None
    home_track: HomeTrack | None = Field(default=None, alias="homeTrack")
    statistics: PersonStatistics | None = None

    @property
    def full_name(self) -> str | None:
        """Return combined first and last name when available."""
        parts = [part for part in (self.first_name, self.last_name) if part]
        return " ".join(parts) if parts else self.short_name


class HorseInfo(AtgBaseModel):
    """Horse metadata for a race start."""

    id: int | None = None
    name: str | None = None
    age: int | None = None
    sex: str | None = None
    money: int | None = None
    record: HorseRecord | None = None
    trainer: PersonInfo | None = None
    shoes: HorseShoes | None = None
    sulky: HorseSulky | None = None
    home_track: HomeTrack | None = Field(default=None, alias="homeTrack")
    statistics: HorseStatistics | None = None


class StartResult(AtgBaseModel):
    """Post-race outcome for a single start."""

    place: int | None = None
    finish_order: int | None = Field(default=None, alias="finishOrder")
    km_time: KmTime | None = Field(default=None, alias="kmTime")
    galloped: bool | None = None
    disqualified: bool | None = None
    prize_money: int | None = Field(default=None, alias="prizeMoney")
    final_odds: float | None = Field(default=None, alias="finalOdds")
    start_number: int | None = Field(default=None, alias="startNumber")


class StartPool(AtgBaseModel):
    """Betting pool entry for a start (vinnare, plats, or marking bet)."""

    odds: int | None = None
    min_odds: int | None = Field(default=None, alias="minOdds")
    max_odds: int | None = Field(default=None, alias="maxOdds")
    bet_distribution: int | None = Field(default=None, alias="betDistribution")


class RaceStart(AtgBaseModel):
    """A single horse/driver start within a race."""

    id: str | None = None
    number: int
    post_position: int | None = Field(default=None, alias="postPosition")
    distance: int | None = None
    scratched: bool = False
    out: bool = False
    horse: HorseInfo | None = None
    driver: PersonInfo | None = None
    result: StartResult | None = None
    pools: dict[str, StartPool] = Field(default_factory=dict)

    def win_odds(self) -> float | None:
        """Return decimal win odds from the vinnare pool, falling back to ``result.final_odds``.

        Non-pool races fetched via ``/races/{race_id}`` omit ``pools`` on each start and
        report closing pre-race win odds in ``result.finalOdds`` instead.
        """
        pool = self.pools.get("vinnare")
        if pool is not None and pool.odds is not None and pool.odds > 0:
            return round(pool.odds / 100.0, 2)
        if (
            not (self.scratched or self.out)
            and self.result is not None
            and self.result.final_odds is not None
            and self.result.final_odds > 0
        ):
            return round(self.result.final_odds, 2)
        return None

    def place_odds(self) -> tuple[float | None, float | None]:
        """Return ``(min_odds, max_odds)`` from the plats pool when > 0."""
        pool = self.pools.get("plats")
        if pool is None:
            return (None, None)
        min_odds = round(pool.min_odds / 100.0, 2) if pool.min_odds and pool.min_odds > 0 else None
        max_odds = round(pool.max_odds / 100.0, 2) if pool.max_odds and pool.max_odds > 0 else None
        return (min_odds, max_odds)

    def bet_distribution_pct(self, game_type: str | None = None) -> float | None:
        """Return marking-bet distribution in percent (0-100) for a pool."""
        if game_type and game_type in self.pools:
            dist = self.pools[game_type].bet_distribution
            if dist is not None:
                return round(dist / 100.0, 2)
        for pool in self.pools.values():
            if pool.bet_distribution is not None:
                return round(pool.bet_distribution / 100.0, 2)
        return None


class RaceData(AtgBaseModel):
    """Complete race card and optional result payload."""

    id: str
    name: str | None = None
    date: str
    number: int
    distance: int | None = None
    start_method: str | None = Field(default=None, alias="startMethod")
    start_time: str | None = Field(default=None, alias="startTime")
    scheduled_start_time: str | None = Field(default=None, alias="scheduledStartTime")
    prize: str | None = None
    terms: list[str] = Field(default_factory=list)
    sport: str | None = None
    status: str | None = None
    track: TrackInfo | None = None
    starts: list[RaceStart] = Field(default_factory=list)

    def first_prize_sek(self) -> int | None:
        """Parse first-place purse in SEK from the Swedish prize string."""
        if not self.prize:
            return None
        match = _FIRST_PRIZE_RE.search(self.prize)
        if not match:
            return None
        digits = match.group(1).replace(".", "")
        return int(digits) if digits.isdigit() else None

    def is_spartrappa(self) -> bool:
        """Return ``True`` when the race name or terms indicate a spårtrappa."""
        text = " ".join(part for part in (self.name or "", *self.terms) if part).casefold()
        return "spårtrappa" in text

    def max_money_sek(self) -> int | None:
        """Parse the upper career-earnings limit in SEK from race proposition terms."""
        if not self.terms:
            return None
        matches: list[int] = []
        for term in self.terms:
            for raw in _MAX_MONEY_RE.findall(term):
                digits = raw.replace(".", "")
                if digits.isdigit():
                    val = int(digits)
                    if val > 0:
                        matches.append(val)
        return max(matches) if matches else None


class GameResponse(AtgBaseModel):
    """Response from ``/games/{game_id}``."""

    id: str
    type: str | None = None
    status: str | None = None
    pools: dict[str, Any] = Field(default_factory=dict)
    races: list[RaceData] = Field(default_factory=list)

    def resolved_game_type(self) -> str:
        """Return explicit game type or infer from the game ID prefix."""
        if self.type:
            return self.type
        return self.id.split("_", 1)[0]
