"""Thin Swedish Streamlit UI for TrottingMind.

All domain logic lives in ``src.data``, ``src.features``, ``src.models``, and ``src.systems``.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import streamlit as st

from src.data import AtgApiClient, RaceDataStore, RawJsonCache, ingest_date_range
from src.features import FeatureConfig, build_features
from src.models import (
    BetDistributionBaseline,
    ConditionalLogitModel,
    LightGBMRankingModel,
    MarketOddsBaseline,
    RaceRankingModel,
    SplitConfig,
    UniformBaseline,
    chronological_split,
    compare_models,
)
from src.systems import (
    GAME_TYPE_CONFIGS,
    OptimizationStrategy,
    backtest_system_builder,
    get_game_type_config,
    legs_from_predictions,
    optimize_system_exact,
    optimize_system_greedy,
)


def main() -> None:
    """Render the TrottingMind Streamlit application."""
    st.set_page_config(page_title="TrottingMind", layout="wide")
    st.title("TrottingMind — Vinnarprediktion & Systemkonstruktion")

    data_dir = Path(st.sidebar.text_input("Datamapp", value="data"))
    store = RaceDataStore(data_dir / "processed")

    tab_data, tab_backtest, tab_systems = st.tabs(
        ["Data & Inhämtning", "Backtest & Modeller", "Systemkonstruktion"]
    )

    with tab_data:
        _render_data_tab(data_dir, store)

    with tab_backtest:
        _render_backtest_tab(store)

    with tab_systems:
        _render_systems_tab(store)


def _render_data_tab(data_dir: Path, store: RaceDataStore) -> None:
    st.header("Lokal databas (Parquet)")
    races = store.load_races()
    starts = store.load_starts()

    col1, col2, col3 = st.columns(3)
    col1.metric("Antal lopp", f"{races.height:,}")
    col2.metric("Antal starter", f"{starts.height:,}")
    if races.height > 0:
        min_d = races["race_date"].min()
        max_d = races["race_date"].max()
        col3.metric("Datumspann", f"{min_d} - {max_d}")
    else:
        col3.metric("Datumspann", "Ingen data")

    st.subheader("Hämta historiska lopp från ATG")
    today = date.today()
    c1, c2 = st.columns(2)
    start_d = c1.date_input("Startdatum", value=today - timedelta(days=7))
    end_d = c2.date_input("Slutdatum", value=today - timedelta(days=1))
    pool_only = st.checkbox("Hämta enbart spelformslopp (snabbare)", value=True)

    if st.button("Hämta data från ATG", type="primary"):
        cache = RawJsonCache(data_dir / "raw")
        with (
            st.spinner("Hämtar data från ATG:s API..."),
            AtgApiClient(cache=cache) as client,
        ):
            summary = ingest_date_range(
                start_d,
                end_d,
                client=client,
                store=store,
                include_all_trot_races=not pool_only,
            )
        st.success(
            f"Klart! Hämtade {summary.races_ingested} lopp och {summary.starts_ingested} starter "
            f"(totalt lagrat: {summary.total_races_stored} lopp)."
        )


def _render_backtest_tab(store: RaceDataStore) -> None:
    st.header("Kronologisk backtest")
    starts = store.load_starts()
    races = store.load_races()
    if starts.height == 0:
        st.info("Ingen lokal data finns än. Hämta historik under fliken 'Data & Inhämtning'.")
        return

    dates = sorted(starts["race_date"].drop_nulls().unique().to_list())
    min_date = date.fromisoformat(str(dates[0]))
    max_date = date.fromisoformat(str(dates[-1]))
    default_train_end = min_date + timedelta(days=max(1, (max_date - min_date).days * 7 // 10))

    c1, c2, c3 = st.columns(3)
    train_end = c1.date_input("Sista träningsdatum", value=min(default_train_end, max_date))
    eval_end = c2.date_input("Sista utvärderingsdatum", value=max_date)
    horse_recent = c3.number_input(
        "Historik per häst (antal lopp)", min_value=1, max_value=30, value=5
    )

    include_ml = st.checkbox("Inkludera Conditional Logit & LightGBM", value=True)

    if st.button("Kör backtest", type="primary"):
        with st.spinner("Beräknar läckagefria features och utvärderar modeller..."):
            featured = (
                build_features(
                    starts,
                    races,
                    config=FeatureConfig(horse_recent_races=int(horse_recent)),
                )
                if include_ml
                else starts
            )
            split = chronological_split(
                featured,
                SplitConfig(train_end_date=train_end, val_end_date=eval_end),
            )
            models: list[RaceRankingModel] = [
                MarketOddsBaseline(),
                BetDistributionBaseline(),
                UniformBaseline(),
            ]
            if include_ml:
                models.extend([ConditionalLogitModel(), LightGBMRankingModel(random_state=42)])

            results = compare_models(models, split.train, split.validation)

        rows = [
            {
                "Modell": r.model_name,
                "Lopp": r.overall_metrics.num_races,
                "Snittrank vinnare": round(r.overall_metrics.mean_winner_rank, 2),
                "Topp-1 (%)": round(r.overall_metrics.top_k_hit_rates.get(1, 0.0) * 100.0, 1),
                "Topp-3 (%)": round(r.overall_metrics.top_k_hit_rates.get(3, 0.0) * 100.0, 1),
                "Topp-5 (%)": round(r.overall_metrics.top_k_hit_rates.get(5, 0.0) * 100.0, 1),
                "Log-loss": round(r.overall_metrics.race_log_loss, 4),
                "Brier": round(r.overall_metrics.brier_score, 4),
                "ECE": round(r.overall_metrics.expected_calibration_error, 4),
            }
            for r in results
        ]
        st.dataframe(pl.DataFrame(rows), use_container_width=True)


def _render_systems_tab(store: RaceDataStore) -> None:
    st.header("Systemkonstruktion (alla rätt mot insats)")
    starts = store.load_starts()
    if starts.height == 0:
        st.info("Ingen lokal data finns än. Hämta historik under fliken 'Data & Inhämtning'.")
        return

    c1, c2, c3 = st.columns(3)
    game_type = c1.selectbox("Spelform", options=sorted(GAME_TYPE_CONFIGS.keys()), index=5)
    max_stake = c2.number_input(
        "Maxinsats (kr)", min_value=1.0, max_value=50000.0, value=200.0, step=25.0
    )
    strategy_choice = c3.selectbox("Strategi", options=["exact", "greedy"], index=0)
    strategy: OptimizationStrategy = "exact" if strategy_choice == "exact" else "greedy"

    game_config = get_game_type_config(str(game_type))
    pool_starts = starts.filter(pl.col("game_type") == game_config.name)

    if pool_starts.height == 0:
        st.warning(f"Hittade inga lagrade omgångar för {game_config.name}.")
        return

    preds = MarketOddsBaseline().fit(pool_starts).predict_proba(pool_starts)
    sys_metrics = backtest_system_builder(
        preds,
        game_config,
        max_stake_sek=float(max_stake),
        strategy=strategy,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kompletta omgångar", sys_metrics.num_games)
    m2.metric(
        "Alla rätt",
        f"{sys_metrics.full_ticket_hits}/{sys_metrics.num_games}"
        if sys_metrics.num_games > 0
        else "0",
    )
    m3.metric(
        "Snitt antal rätt",
        f"{sys_metrics.avg_legs_correct:.2f}/{game_config.num_legs}"
        if sys_metrics.num_games > 0
        else "-",
    )
    m4.metric(
        "Snittinsats",
        f"{sys_metrics.avg_stake_sek:.1f} kr" if sys_metrics.num_games > 0 else "-",
    )

    game_ids = sorted(pool_starts["game_id"].drop_nulls().unique().to_list(), reverse=True)
    selected_game = st.selectbox("Inspektera system för enskild omgång", options=game_ids)
    if selected_game:
        game_preds = preds.filter(pl.col("game_id") == selected_game)
        legs = legs_from_predictions(game_preds)
        if len(legs) == game_config.num_legs:
            system = (
                optimize_system_exact(
                    legs, game_config, max_stake_sek=float(max_stake), game_id=str(selected_game)
                )
                if strategy == "exact"
                else optimize_system_greedy(
                    legs, game_config, max_stake_sek=float(max_stake), game_id=str(selected_game)
                )
            )
            st.write(
                f"**{system.num_rows} rader — {system.stake_sek:.2f} kr** "
                f"(förväntad chans till alla rätt: {system.expected_hit_prob * 100:.1f}%, "
                f"spikar: {system.num_bankers})"
            )
            leg_rows = [
                {
                    "Avd": leg.leg_number,
                    "Antal hästar": leg.num_selected,
                    "Startnummer": ", ".join(str(n) for n in leg.start_numbers),
                    "Avdelningschans (%)": round(leg.leg_hit_prob * 100.0, 1),
                }
                for leg in system.legs
            ]
            st.dataframe(pl.DataFrame(leg_rows), use_container_width=True)


if __name__ == "__main__":
    main()
