"""Tests for ATG API Pydantic schemas and parsing helpers."""

from __future__ import annotations

from src.data.schemas import GameResponse, KmTime, RaceData


def test_km_time_to_seconds_and_code() -> None:
    assert KmTime(minutes=1, seconds=11, tenths=6).to_seconds() == 71.6
    assert KmTime(code="kubu").to_seconds() is None


def test_race_and_start_schema_parsing() -> None:
    payload = {
        "id": "V85_2025-11-15_14_3",
        "type": "V85",
        "status": "results",
        "races": [
            {
                "id": "2025-11-15_14_3",
                "name": "Breeders' Crown",
                "date": "2025-11-15",
                "number": 3,
                "distance": 2140,
                "startMethod": "auto",
                "prize": "Pris: 800.000-400.000-200.000 kr.",
                "sport": "trot",
                "status": "results",
                "track": {
                    "id": 14,
                    "name": "Eskilstuna",
                    "countryCode": "SE",
                    "condition": "light",
                },
                "starts": [
                    {
                        "number": 6,
                        "postPosition": 6,
                        "distance": 2140,
                        "horse": {
                            "id": 1001,
                            "name": "Test Horse",
                            "age": 3,
                            "sex": "mare",
                            "money": 1500000,
                            "record": {
                                "code": "aK",
                                "time": {"minutes": 1, "seconds": 11, "tenths": 1},
                            },
                            "shoes": {
                                "reported": True,
                                "front": {"hasShoe": False, "changed": True},
                                "back": {"hasShoe": False, "changed": False},
                            },
                            "sulky": {
                                "reported": True,
                                "type": {"code": "AM", "changed": False},
                            },
                            "trainer": {"id": 50, "firstName": "Anna", "lastName": "Svensson"},
                        },
                        "driver": {"id": 60, "firstName": "Erik", "lastName": "Adielsson"},
                        "result": {
                            "place": 1,
                            "finishOrder": 1,
                            "kmTime": {"minutes": 1, "seconds": 11, "tenths": 6},
                            "prizeMoney": 800000,
                            "finalOdds": 3.41,
                        },
                        "pools": {
                            "vinnare": {"odds": 341},
                            "plats": {"minOdds": 145, "maxOdds": 145},
                            "V85": {"betDistribution": 2540},
                        },
                    },
                    {
                        "number": 15,
                        "scratched": True,
                        "pools": {
                            "vinnare": {"odds": 0},
                            "plats": {"minOdds": 0, "maxOdds": 0},
                            "V85": {"betDistribution": 7},
                        },
                    },
                ],
            }
        ],
    }

    game = GameResponse.model_validate(payload)
    assert game.resolved_game_type() == "V85"
    race = game.races[0]
    assert race.first_prize_sek() == 800_000

    winner = race.starts[0]
    assert winner.win_odds() == 3.41
    assert winner.place_odds() == (1.45, 1.45)
    assert winner.bet_distribution_pct("V85") == 25.4
    assert winner.driver is not None
    assert winner.driver.full_name == "Erik Adielsson"

    scratched = race.starts[1]
    assert scratched.scratched is True
    assert scratched.win_odds() is None
    assert scratched.place_odds() == (None, None)
    assert scratched.bet_distribution_pct("V85") == 0.07


def test_first_prize_returns_none_when_missing_or_unparseable() -> None:
    race = RaceData(id="r1", date="2025-11-15", number=1, prize="No purse text")
    assert race.first_prize_sek() is None


def test_max_money_sek_parses_proposition_terms() -> None:
    r1 = RaceData(
        id="r1",
        date="2025-11-15",
        number=1,
        terms=["3-åriga och äldre högst 500.000 kr."],
    )
    r2 = RaceData(
        id="r2",
        date="2025-11-15",
        number=2,
        terms=["3-åriga och äldre 100.001 - 350.000 kr."],
    )
    r3 = RaceData(id="r3", date="2025-11-15", number=3, terms=["Alla hästar."])
    assert r1.max_money_sek() == 500_000
    assert r2.max_money_sek() == 350_000
    assert r3.max_money_sek() is None


def test_win_odds_falls_back_to_final_odds_when_pools_omitted() -> None:
    race = RaceData.model_validate(
        {
            "id": "2026-01-01_63_1",
            "date": "2026-01-01",
            "number": 1,
            "starts": [
                {"number": 1, "result": {"place": 1, "finalOdds": 4.75}},
                {"number": 2, "scratched": True, "result": {"finalOdds": 9.5}},
            ],
        }
    )
    assert race.starts[0].win_odds() == 4.75
    assert race.starts[1].win_odds() is None
