"""Thin Swedish Streamlit UI for TrottingMind.

All domain logic lives in ``src.data``, ``src.features``, ``src.models``, and ``src.systems``.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from src.data import (
    AtgApiClient,
    AtgApiError,
    RaceDataStore,
    RawJsonCache,
    UpcomingGameInfo,
    fetch_upcoming_game_snapshot,
    list_games_for_date,
)
from src.features import FeatureConfig, build_features
from src.models import (
    ML_MODEL_NAMES,
    MODEL_NAMES,
    PRE_DEADLINE_MODEL_NAMES,
    MarketOddsBaseline,
    RaceRankingModel,
    SplitConfig,
    chronological_split,
    create_ranking_model,
    create_ranking_models,
    evaluate_predictions,
)
from src.systems import (
    DEFAULT_MAX_COUPONS,
    GAME_TYPE_CONFIGS,
    OPTIMIZATION_STRATEGIES,
    BettingSystem,
    MultiCouponSystem,
    OptimizationStrategy,
    SystemBacktestMetrics,
    attach_race_order_metadata,
    backtest_system_builder,
    build_system,
    evaluate_system_on_game,
    extract_winners_by_race,
    get_game_type_config,
    legs_from_predictions,
)
from src.ui.ingest_runner import BackgroundIngestManager

MODEL_OPTIONS: tuple[str, ...] = tuple(name for name in MODEL_NAMES if name != "uniform")
# Before a pool game's deadline the win pool is too thin for closing-odds models.
UPCOMING_MODEL_OPTIONS: tuple[str, ...] = (*PRE_DEADLINE_MODEL_NAMES, "market_odds")
STRATEGY_LABELS: dict[OptimizationStrategy, str] = {
    "multi_coupon": "Flera kuponger (högst chans)",
    "exact": "En kupong (exakt optimum)",
    "greedy": "En kupong (girig)",
}


def main() -> None:
    """Render the TrottingMind Streamlit application."""
    st.set_page_config(page_title="TrottingMind", layout="wide")
    st.title("TrottingMind — Vinnarprediktion & Systemkonstruktion")

    data_dir = Path(st.sidebar.text_input("Datamapp", value="data"))
    store = RaceDataStore(data_dir / "processed")

    tab_data, tab_backtest, tab_systems, tab_upcoming = st.tabs(
        [
            "Data & Inhämtning",
            "Backtest & Modeller",
            "Systemkonstruktion",
            "Kommande omgångar",
        ]
    )

    with tab_data:
        _render_data_tab(data_dir, store)

    with tab_backtest:
        _render_backtest_tab(store)

    with tab_systems:
        _render_systems_tab(store)

    with tab_upcoming:
        _render_upcoming_tab(data_dir, store)


@st.cache_resource
def _get_ingest_manager() -> BackgroundIngestManager:
    return BackgroundIngestManager()


def _store_signature(processed_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Return a lightweight signature of the processed Parquet files for cache invalidation."""
    entries: list[tuple[str, int, int]] = []
    for filename in ("races.parquet", "starts.parquet"):
        path = processed_dir / filename
        if path.exists():
            stat = path.stat()
            entries.append((filename, stat.st_mtime_ns, stat.st_size))
        else:
            entries.append((filename, 0, 0))
    return tuple(entries)


@st.cache_data(show_spinner=False)
def _load_raw_dataset(
    processed_dir_str: str,
    signature: tuple[tuple[str, int, int], ...],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load processed ``(races, starts)`` once per Parquet version."""
    del signature
    store = RaceDataStore(Path(processed_dir_str))
    return store.load_races(), store.load_starts()


@st.cache_data(show_spinner=False)
def _load_featured_dataset(
    processed_dir_str: str,
    signature: tuple[tuple[str, int, int], ...],
    horse_recent_races: int = 5,
) -> pl.DataFrame:
    """Load processed starts/races and compute leakage-free features once per data version."""
    races, starts = _load_raw_dataset(processed_dir_str, signature)
    return build_features(
        starts,
        races,
        config=FeatureConfig(horse_recent_races=horse_recent_races),
    )


@st.cache_data(show_spinner=False)
def _predict_for_systems_cached(
    processed_dir_str: str,
    signature: tuple[tuple[str, int, int], ...],
    model_name: str,
    game_type: str,
    train_end_iso: str | None,
) -> pl.DataFrame:
    """Compute and cache per-game predictions for the system construction tab."""
    all_races, all_starts = _load_raw_dataset(processed_dir_str, signature)
    if model_name not in ML_MODEL_NAMES:
        model = create_ranking_model(model_name)
        pool_starts = all_starts.filter(pl.col("game_type") == game_type)
        pool_starts = attach_race_order_metadata(pool_starts, all_races)
        return model.fit(pool_starts).predict_proba(pool_starts)

    if train_end_iso is None or all_starts.height == 0:
        return all_starts.head(0)
    train_end = date.fromisoformat(train_end_iso)
    max_date = date.fromisoformat(str(all_starts["race_date"].max()))
    featured = _load_featured_dataset(processed_dir_str, signature)
    split = chronological_split(
        featured,
        SplitConfig(train_end_date=train_end, val_end_date=max_date),
    )
    eval_pool = split.validation.filter(pl.col("game_type") == game_type)
    if split.train.height == 0 or eval_pool.height == 0:
        return eval_pool
    fitted = _fit_cached_model(processed_dir_str, signature, model_name, train_end_iso)
    return fitted.predict_proba(eval_pool)


@st.cache_data(show_spinner=False)
def _backtest_systems_cached(
    processed_dir_str: str,
    signature: tuple[tuple[str, int, int], ...],
    model_name: str,
    game_type: str,
    train_end_iso: str | None,
    max_stake_sek: float,
    strategy: OptimizationStrategy,
    max_coupons: int,
) -> SystemBacktestMetrics:
    """Run and cache system backtesting so stepping stakes doesn't stall or crash the UI."""
    preds = _predict_for_systems_cached(
        processed_dir_str, signature, model_name, game_type, train_end_iso
    )
    game_config = get_game_type_config(game_type)
    return backtest_system_builder(
        preds,
        game_config,
        max_stake_sek=max_stake_sek,
        strategy=strategy,
        max_coupons=max_coupons,
    )


@st.cache_resource(show_spinner=False)
def _fit_cached_model(
    processed_dir_str: str,
    signature: tuple[tuple[str, int, int], ...],
    model_name: str,
    train_end_iso: str,
    horse_recent_races: int = 5,
) -> RaceRankingModel:
    """Fit a ranking model once for a given ``(dataset, model, train_end)`` combination."""
    featured = _load_featured_dataset(processed_dir_str, signature, horse_recent_races)
    train_df = featured.filter(pl.col("race_date") <= train_end_iso)
    return create_ranking_model(model_name).fit(train_df)


@st.fragment(run_every="2s")
def _render_live_db_metrics(
    data_dir: Path,
    base_date_span: str,
    manager: BackgroundIngestManager,
) -> None:
    snap = manager.snapshot()
    col1, col2, col3 = st.columns(3)
    if snap.data_dir == data_dir:
        races_delta = f"+{snap.races_added:,}" if snap.races_added > 0 else None
        starts_delta = f"+{snap.starts_added:,}" if snap.starts_added > 0 else None
        col1.metric("Antal lopp", f"{snap.total_races_stored:,}", delta=races_delta)
        col2.metric("Antal starter", f"{snap.total_starts_stored:,}", delta=starts_delta)
    else:
        col1.metric("Antal lopp", "-")
        col2.metric("Antal starter", "-")
    col3.metric("Datumspann", base_date_span)


@st.fragment(run_every="2s")
def _render_live_ingest_progress(manager: BackgroundIngestManager) -> None:
    snap = manager.snapshot()
    if snap.status != "running":
        st.rerun(scope="app")
        return

    fraction = snap.days_done / snap.total_days if snap.total_days > 0 else 0.0
    day_label = snap.current_day.isoformat() if snap.current_day else ""
    delta_suffix = f" (+{snap.races_added:,} nya)" if snap.races_added > 0 else ""
    st.progress(
        min(1.0, max(0.0, fraction)),
        text=f"{snap.total_races_stored:,} lopp lagrade{delta_suffix} — {day_label}",
    )
    if st.button("Avbryt inhämtning"):
        manager.cancel()
        st.rerun(scope="app")


def _render_data_tab(data_dir: Path, store: RaceDataStore) -> None:
    st.header("Lokal databas (Parquet)")
    sig = _store_signature(store.processed_dir)
    races, starts = _load_raw_dataset(str(store.processed_dir), sig)

    if races.height > 0:
        date_span = f"{races['race_date'].min()} - {races['race_date'].max()}"
    else:
        date_span = "Ingen data"

    manager = _get_ingest_manager()
    snap = manager.snapshot()
    is_running = snap.status == "running"

    if is_running and snap.data_dir == data_dir:
        _render_live_db_metrics(data_dir, date_span, manager)
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Antal lopp", f"{races.height:,}")
        col2.metric("Antal starter", f"{starts.height:,}")
        col3.metric("Datumspann", date_span)

    st.subheader("Hämta historiska lopp från ATG")
    st.caption(
        "Tips: För tillförlitlig ML-träning och häst-/kusk-/tränarhistorik rekommenderas "
        "minst 6-12 månaders historik inklusive vanliga travlopp (inte bara spelformslopp)."
    )
    today = date.today()
    c1, c2 = st.columns(2)
    start_d = c1.date_input("Startdatum", value=today - timedelta(days=7))
    end_d = c2.date_input("Slutdatum", value=today - timedelta(days=1))
    pool_only = st.checkbox(
        "Hämta enbart spelformslopp (snabbare, men ger glesare hästhistorik)",
        value=False,
    )

    if st.button("Hämta data från ATG", type="primary", disabled=is_running):
        if end_d < start_d:
            st.error("Slutdatum måste vara samma som eller efter startdatum.")
        else:
            manager.start(
                data_dir,
                start_d,
                end_d,
                include_all_trot_races=not pool_only,
                initial_races_stored=races.height,
                initial_starts_stored=starts.height,
            )
            st.rerun()

    if is_running:
        _render_live_ingest_progress(manager)
    elif snap.status == "completed" and snap.summary is not None:
        st.success(
            f"Klart! Hämtade {snap.summary.races_ingested:,} lopp och "
            f"{snap.summary.starts_ingested:,} starter "
            f"(totalt lagrat: {snap.summary.total_races_stored:,} lopp)."
        )
    elif snap.status == "cancelled" and snap.summary is not None:
        st.warning(f"Inhämtningen avbröts ({snap.summary.total_races_stored:,} lopp lagrade).")
    elif snap.status == "failed":
        st.error(f"Fel vid inhämtning: {snap.error}")


def _render_backtest_tab(store: RaceDataStore) -> None:
    st.header("Kronologisk backtest")
    sig = _store_signature(store.processed_dir)
    _, starts = _load_raw_dataset(str(store.processed_dir), sig)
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

    include_ml = st.checkbox("Inkludera ML-modeller (benter & fundamental)", value=True)
    st.caption(
        "ML-modellerna använder endast information som finns före spelstopp "
        "(dynamiska styrkeratings, delmodeller och streckfördelning)."
    )

    if st.button("Kör backtest", type="primary"):
        with st.spinner("Beräknar läckagefria features och utvärderar modeller..."):
            sig = _store_signature(store.processed_dir)
            featured = (
                _load_featured_dataset(str(store.processed_dir), sig, int(horse_recent))
                if include_ml
                else starts
            )
            split = chronological_split(
                featured,
                SplitConfig(train_end_date=train_end, val_end_date=eval_end),
            )
            rows: list[dict[str, object]] = []
            for model in create_ranking_models(include_ml=include_ml):
                if model.name in ML_MODEL_NAMES:
                    fitted = _fit_cached_model(
                        str(store.processed_dir),
                        sig,
                        model.name,
                        train_end.isoformat(),
                        int(horse_recent),
                    )
                else:
                    fitted = model.fit(split.train)
                preds = fitted.predict_proba(split.validation)
                m = evaluate_predictions(preds, model_name=model.name)
                rows.append(
                    {
                        "Modell": model.name,
                        "Lopp": m.num_races,
                        "Snittrank vinnare": round(m.mean_winner_rank, 2),
                        "Topp-1 (%)": round(m.top_k_hit_rates.get(1, 0.0) * 100.0, 1),
                        "Topp-3 (%)": round(m.top_k_hit_rates.get(3, 0.0) * 100.0, 1),
                        "Topp-5 (%)": round(m.top_k_hit_rates.get(5, 0.0) * 100.0, 1),
                        "Log-loss": round(m.race_log_loss, 4),
                        "Brier": round(m.brier_score, 4),
                        "ECE": round(m.expected_calibration_error, 4),
                    }
                )
        st.dataframe(pl.DataFrame(rows), use_container_width=True)


@st.fragment
def _render_systems_tab(store: RaceDataStore) -> None:
    st.header("Systemkonstruktion (alla rätt mot insats)")
    sig = _store_signature(store.processed_dir)
    _, starts = _load_raw_dataset(str(store.processed_dir), sig)
    if starts.height == 0:
        st.info("Ingen lokal data finns än. Hämta historik under fliken 'Data & Inhämtning'.")
        return

    game_options = sorted(GAME_TYPE_CONFIGS.keys())
    default_game_idx = game_options.index("V75") if "V75" in game_options else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    game_type = c1.selectbox("Spelform", options=game_options, index=default_game_idx)
    game_config = get_game_type_config(str(game_type))
    min_stake = max(1.0, float(game_config.row_price_sek))
    if (
        "systems_max_stake" in st.session_state
        and st.session_state["systems_max_stake"] is not None
        and float(st.session_state["systems_max_stake"]) < min_stake
    ):
        st.session_state["systems_max_stake"] = min_stake
    model_name = c2.selectbox("Modell", options=list(MODEL_OPTIONS), index=0)
    max_stake_raw = c3.number_input(
        "Maxinsats (kr)",
        min_value=min_stake,
        max_value=50000.0,
        value=max(200.0, min_stake),
        step=25.0,
        key="systems_max_stake",
    )
    strategy, max_coupons = _strategy_inputs(c4, c5, key_prefix="systems")

    if max_stake_raw is None or float(max_stake_raw) < game_config.row_price_sek:
        st.warning(
            f"Maxinsats måste vara minst {game_config.row_price_sek:.2f} kr för {game_config.name}."
        )
        return
    max_stake = float(max_stake_raw)

    pool_starts = starts.filter(pl.col("game_type") == game_config.name)

    if pool_starts.height == 0:
        st.warning(f"Hittade inga lagrade omgångar för {game_config.name}.")
        return

    train_end: date | None = None
    if model_name in ML_MODEL_NAMES:
        all_dates = sorted(starts["race_date"].drop_nulls().unique().to_list())
        min_d = date.fromisoformat(str(all_dates[0]))
        max_d = date.fromisoformat(str(all_dates[-1]))
        default_cutoff = min_d + timedelta(days=max(1, (max_d - min_d).days * 7 // 10))
        train_end = st.date_input(
            "Sista träningsdatum (ML-modellen utvärderas endast på senare omgångar)",
            value=min(default_cutoff, max_d),
            key="systems_train_end",
        )

    train_end_iso = train_end.isoformat() if train_end is not None else None
    with st.spinner("Beräknar sannolikheter och bygger system..."):
        preds = _predict_for_systems_cached(
            str(store.processed_dir),
            sig,
            str(model_name),
            game_config.name,
            train_end_iso,
        )
        if preds.height == 0:
            st.info(
                "Inga utvärderingsomgångar finns efter valt träningsdatum. "
                "Välj ett tidigare träningsdatum eller hämta mer historik."
            )
            return

        try:
            sys_metrics = _backtest_systems_cached(
                str(store.processed_dir),
                sig,
                str(model_name),
                game_config.name,
                train_end_iso,
                max_stake,
                strategy,
                max_coupons,
            )
        except ValueError as exc:
            st.warning(f"Kunde inte bygga system för vald insats: {exc}")
            return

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

    if sys_metrics.num_games > 0 and sys_metrics.tier_hits:
        tier_summary = " | ".join(
            f"**{tier} rätt:** {count}" for tier, count in sys_metrics.tier_hits.items()
        )
        st.caption(f"Vinstgrupper: {tier_summary}")

    game_ids = sorted(preds["game_id"].drop_nulls().unique().to_list(), reverse=True)
    selected_game = st.selectbox("Inspektera system för enskild omgång", options=game_ids)
    if selected_game:
        game_preds = preds.filter(pl.col("game_id") == selected_game)
        legs = legs_from_predictions(game_preds)
        if len(legs) == game_config.num_legs:
            try:
                system = build_system(
                    legs,
                    game_config,
                    max_stake_sek=max_stake,
                    strategy=strategy,
                    max_coupons=max_coupons,
                    game_id=str(selected_game),
                )
            except ValueError as exc:
                st.warning(f"Kunde inte bygga system för vald omgång: {exc}")
                return
            _render_system(
                system,
                winners_by_race=extract_winners_by_race(game_preds),
                winner_names=_winner_labels_by_race(game_preds),
            )


@st.fragment
def _render_upcoming_tab(data_dir: Path, store: RaceDataStore) -> None:
    st.header("Kommande omgångar (live från ATG)")
    st.caption(
        "Hämtar aktuell startlista, strykningar, odds och streckprocent live från ATG "
        "och sparar en tidsstämplad förhandssnapshot i råcachen."
    )

    c1, c2 = st.columns([1, 2])
    target_date = c1.date_input("Datum", value=date.today(), key="upcoming_date")
    if c2.button("Sök omgångar på ATG", key="upcoming_search"):
        cache = RawJsonCache(data_dir / "raw")
        try:
            with (
                st.spinner("Hämtar tävlingskalender från ATG..."),
                AtgApiClient(cache=cache) as client,
            ):
                games = list_games_for_date(target_date, client=client, use_cache=False)
            st.session_state["upcoming_games"] = games
        except AtgApiError as exc:
            st.error(f"Kunde inte hämta kalender från ATG: {exc}")

    games: list[UpcomingGameInfo] = st.session_state.get("upcoming_games", [])
    if not games:
        st.info("Klicka på 'Sök omgångar på ATG' för att lista spelformer för valt datum.")
        return

    game_labels = {g.game_id: _format_upcoming_label(g) for g in games}
    selected_id = st.selectbox(
        "Välj omgång",
        options=[g.game_id for g in games],
        format_func=lambda gid: game_labels.get(str(gid), str(gid)),
        key="upcoming_game_select",
    )
    selected_info = next(g for g in games if g.game_id == selected_id)
    selected_config = get_game_type_config(selected_info.game_type)
    min_upcoming_stake = max(1.0, float(selected_config.row_price_sek))
    if (
        "upcoming_max_stake" in st.session_state
        and st.session_state["upcoming_max_stake"] is not None
        and float(st.session_state["upcoming_max_stake"]) < min_upcoming_stake
    ):
        st.session_state["upcoming_max_stake"] = min_upcoming_stake

    u1, u2, u3 = st.columns(3)
    model_name = u1.selectbox(
        "Modell", options=list(UPCOMING_MODEL_OPTIONS), index=0, key="upcoming_model"
    )
    max_stake_raw = u2.number_input(
        "Maxinsats (kr)",
        min_value=min_upcoming_stake,
        max_value=50000.0,
        value=max(200.0, min_upcoming_stake),
        step=25.0,
        key="upcoming_max_stake",
    )
    u4, u5 = st.columns(2)
    strategy, max_coupons = _strategy_inputs(u3, u4, key_prefix="upcoming")
    u5.caption(
        "Vinnaroddsen är opålitliga långt före start. ML-modellerna här bygger därför på "
        "streckfördelningen. Hämta snapshot så nära spelstopp som möjligt."
    )

    if st.button("Hämta live-snapshot & bygg system", type="primary", key="upcoming_build"):
        cache = RawJsonCache(data_dir / "raw")
        try:
            with (
                st.spinner("Hämtar live-data och sparar förhandssnapshot..."),
                AtgApiClient(cache=cache) as client,
            ):
                upcoming_races, upcoming_starts, snapshot_path = fetch_upcoming_game_snapshot(
                    selected_info.game_id, client=client
                )
            st.session_state["upcoming_snapshot"] = {
                "game_id": selected_info.game_id,
                "game_type": selected_info.game_type,
                "races": upcoming_races,
                "starts": upcoming_starts,
                "snapshot_path": str(snapshot_path),
            }
        except AtgApiError as exc:
            st.error(f"Kunde inte hämta omgång från ATG: {exc}")
            return

    cached_snap = st.session_state.get("upcoming_snapshot")
    if cached_snap is None or cached_snap.get("game_id") != selected_info.game_id:
        return

    upcoming_races = cached_snap["races"]
    upcoming_starts = cached_snap["starts"]
    snapshot_path = cached_snap["snapshot_path"]
    if upcoming_starts.height == 0:
        st.warning("Omgången saknar startlista ännu.")
        return

    game_config = get_game_type_config(str(cached_snap["game_type"]))
    with st.spinner("Beräknar sannolikheter och bygger system..."):
        preds = _predict_upcoming_game(
            model_name=str(model_name),
            upcoming_starts=upcoming_starts,
            upcoming_races=upcoming_races,
            store=store,
            cached_snap=cached_snap,
        )
    legs = legs_from_predictions(preds)
    if len(legs) != game_config.num_legs:
        st.warning(f"Hittade {len(legs)} av {game_config.num_legs} avdelningar med aktiva hästar.")
        return

    if max_stake_raw is None or float(max_stake_raw) < game_config.row_price_sek:
        st.warning(
            f"Maxinsats måste vara minst {game_config.row_price_sek:.2f} kr för {game_config.name}."
        )
        return

    try:
        system = build_system(
            legs,
            game_config,
            max_stake_sek=float(max_stake_raw),
            strategy=strategy,
            max_coupons=max_coupons,
            game_id=selected_info.game_id,
        )
    except ValueError as exc:
        st.warning(f"Kunde inte bygga system för vald insats: {exc}")
        return
    st.success(f"Snapshot sparad: `{snapshot_path}`")
    _render_system(system)


def _strategy_inputs(
    strategy_col: DeltaGenerator,
    coupons_col: DeltaGenerator,
    *,
    key_prefix: str,
) -> tuple[OptimizationStrategy, int]:
    """Render the strategy picker and, for multi-coupon systems, the coupon limit."""
    strategy: OptimizationStrategy = strategy_col.selectbox(
        "Strategi",
        options=list(OPTIMIZATION_STRATEGIES),
        index=0,
        format_func=lambda s: STRATEGY_LABELS[s],
        key=f"{key_prefix}_strategy",
    )
    max_coupons = DEFAULT_MAX_COUPONS
    if strategy == "multi_coupon":
        max_coupons = int(
            coupons_col.number_input(
                "Max antal kuponger",
                min_value=1,
                max_value=100,
                value=DEFAULT_MAX_COUPONS,
                key=f"{key_prefix}_max_coupons",
            )
        )
    return strategy, max_coupons


def _render_system(
    system: BettingSystem | MultiCouponSystem,
    *,
    winners_by_race: dict[str, set[int]] | None = None,
    winner_names: dict[str, str] | None = None,
) -> None:
    """Show a constructed system coupon by coupon, with outcomes when results exist."""
    coupons = system.coupons if isinstance(system, MultiCouponSystem) else (system,)
    num_legs = len(coupons[0].legs)
    winners = winners_by_race or {}
    has_results = any(bool(winners.get(leg.race_id)) for leg in coupons[0].legs)
    result_suffix = ""
    if has_results:
        outcome = evaluate_system_on_game(system, winners)
        result_suffix = f", utfall: {outcome.legs_correct}/{num_legs} rätt"
    coupon_suffix = f", kuponger: {len(coupons)}" if len(coupons) > 1 else ""
    st.write(
        f"**{system.num_rows} rader — {system.stake_sek:.2f} kr** "
        f"(förväntad chans till alla rätt: {system.expected_hit_prob * 100:.1f}%, "
        f"spikar: {system.num_bankers}{coupon_suffix}{result_suffix})"
    )

    for coupon_idx, coupon in enumerate(coupons, start=1):
        if len(coupons) > 1:
            st.markdown(
                f"**Kupong {coupon_idx}** — {coupon.num_rows} rader, "
                f"{coupon.stake_sek:.2f} kr, chans {coupon.expected_hit_prob * 100:.2f}%"
            )
        leg_rows: list[dict[str, object]] = []
        for leg in coupon.legs:
            row: dict[str, object] = {
                "Avd": leg.leg_number,
                "Antal hästar": leg.num_selected,
                "Valda hästar": ", ".join(
                    f"{c.start_number} {c.horse_name}" if c.horse_name else str(c.start_number)
                    for c in leg.selected
                ),
                "Avdelningschans (%)": round(leg.leg_hit_prob * 100.0, 1),
            }
            if has_results:
                race_winners = winners.get(leg.race_id, set())
                is_hit = any(n in race_winners for n in leg.start_numbers)
                row["Vinnare"] = (winner_names or {}).get(
                    leg.race_id, ", ".join(str(w) for w in sorted(race_winners)) or "-"
                )
                row["Utfall"] = ("Träff" if is_hit else "Miss") if race_winners else "-"
            leg_rows.append(row)
        st.dataframe(pl.DataFrame(leg_rows), use_container_width=True)


def _predict_upcoming_game(
    *,
    model_name: str,
    upcoming_starts: pl.DataFrame,
    upcoming_races: pl.DataFrame,
    store: RaceDataStore,
    cached_snap: dict[str, object] | None = None,
) -> pl.DataFrame:
    if model_name not in ML_MODEL_NAMES:
        model = create_ranking_model(model_name)
        enriched = attach_race_order_metadata(upcoming_starts, upcoming_races)
        return model.fit(enriched).predict_proba(enriched)

    sig = _store_signature(store.processed_dir)
    cached_eval = cached_snap.get("eval_featured") if cached_snap is not None else None
    cached_cutoff = cached_snap.get("train_cutoff") if cached_snap is not None else None
    if (
        cached_snap is not None
        and cached_snap.get("eval_featured_sig") == sig
        and isinstance(cached_eval, pl.DataFrame)
        and isinstance(cached_cutoff, str)
    ):
        eval_featured = cached_eval
        train_cutoff = cached_cutoff
    else:
        hist_starts = store.load_starts()
        hist_races = store.load_races()
        upcoming_min_date = str(upcoming_starts["race_date"].min())
        train_starts = hist_starts.filter(pl.col("race_date") < upcoming_min_date)
        if train_starts.height == 0:
            st.warning("Ingen historik före omgångens datum — faller tillbaka på market_odds.")
            return MarketOddsBaseline().fit(upcoming_starts).predict_proba(upcoming_starts)

        train_cutoff = str(train_starts["race_date"].max())
        combined_starts = pl.concat([train_starts, upcoming_starts], how="vertical")
        combined_races = (
            pl.concat(
                [hist_races.filter(pl.col("race_date") < upcoming_min_date), upcoming_races],
                how="vertical",
            )
            if hist_races.height > 0
            else upcoming_races
        )
        featured = build_features(combined_starts, combined_races)
        upcoming_ids = list(upcoming_starts["race_id"].unique().to_list())
        eval_featured = featured.filter(pl.col("race_id").is_in(upcoming_ids))
        if cached_snap is not None:
            cached_snap["eval_featured"] = eval_featured
            cached_snap["eval_featured_sig"] = sig
            cached_snap["train_cutoff"] = train_cutoff

    fitted = _fit_cached_model(str(store.processed_dir), sig, model_name, train_cutoff)
    return fitted.predict_proba(eval_featured)


def _format_upcoming_label(game: UpcomingGameInfo) -> str:
    tracks = ", ".join(game.track_names) or game.game_id
    time_part = (
        f" ({game.scheduled_start_time[11:16]})"
        if game.scheduled_start_time and len(game.scheduled_start_time) >= 16
        else ""
    )
    return f"{game.game_type} — {tracks}{time_part}"


def _winner_labels_by_race(game_df: pl.DataFrame) -> dict[str, str]:
    if "is_winner" not in game_df.columns:
        return {}
    has_name = "horse_name" in game_df.columns
    cols = ["race_id", "start_number", *(["horse_name"] if has_name else [])]
    winners = game_df.filter(
        ~pl.col("scratched").fill_null(False) & pl.col("is_winner").fill_null(False)
    ).select(cols)
    grouped: dict[str, list[str]] = {}
    for row in winners.iter_rows(named=True):
        label = (
            f"{int(row['start_number'])} {row['horse_name']}"
            if has_name and row.get("horse_name")
            else str(int(row["start_number"]))
        )
        grouped.setdefault(str(row["race_id"]), []).append(label)
    return {rid: ", ".join(labels) for rid, labels in grouped.items()}


if __name__ == "__main__":
    main()
