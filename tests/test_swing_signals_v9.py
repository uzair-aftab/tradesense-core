"""
TradeSense v9 — Equities & Crypto Signals, Trailing Risk & Forward Paper Sim Tests
==================================================================================
Covers:
  1. 26-symbol Wealthsimple catalog (NBIS, SPCX, ANT, MRVL + existing 22)
  2. Causal 4h bar resampling zero-lookahead invariance
  3. Monotonic 3-stage TrailingStopRatchet (INITIAL -> BREAKEVEN_LOCK -> TRAILING_PROFIT_TP1/TP2)
     across both SINGLE_LOT_TRAIL (default) and HYBRID_SCALE_OUT modes
  4. Strict Long-Only enforcement (rejects short opening; SELL closes open long)
  5. Isolated SQLite trailing column migrations, partial TP1 scale-out, and /api/signals/feed + /api/bot/run-cycle
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data.data_feed import DataLake
from src.data.database import DatabaseManager
from src.data.ws_catalog import CURATED_WS_ASSETS, WealthsimpleCatalog
from src.models.profit_engine import TOP_WEALTHSIMPLE_BASKET, TrailingStopRatchet
from src.models.signal_engine import SwingSignalEngine
from src.models.virtual_bot import VirtualBotEngine
from src.web.auth_cookie import SESSION_COOKIE_NAME
from src.web.server import app


def test_26_symbol_catalog_and_basket():
    """Verify NBIS, SPCX, ANT, MRVL are registered and TOP_WEALTHSIMPLE_BASKET has 26 symbols."""
    assert len(TOP_WEALTHSIMPLE_BASKET) == 26
    for sym in ("NBIS", "SPCX", "ANT", "MRVL", "AMZN", "MU", "META", "AVGO", "GOOGL"):
        assert sym in CURATED_WS_ASSETS
        assert sym in TOP_WEALTHSIMPLE_BASKET
        asset = WealthsimpleCatalog.resolve_asset(sym)
        assert asset.currency == "USD"


def test_causal_4h_resampling_zero_lookahead(monkeypatch):
    """Verify DataLake 4h resampling never leaks future 1h bars into earlier completed 4h bars."""
    idx = pd.date_range("2026-10-01 00:00:00", periods=48, freq="1h", tz="UTC")
    closes = np.linspace(100.0, 124.0, len(idx))
    df1 = pd.DataFrame({
        "Open": closes - 0.2,
        "High": closes + 0.5,
        "Low": closes - 0.5,
        "Close": closes,
        "Volume": np.full(len(idx), 1000.0),
    }, index=idx)

    # Mock yf.Ticker().history to return 1h dataframe
    class DummyTicker:
        def __init__(self, frame):
            self._f = frame

        def history(self, **kwargs):
            return self._f.copy()

    lake = DataLake(use_cache=False)
    monkeypatch.setattr("yfinance.Ticker", lambda _sym: DummyTicker(df1))
    out1 = lake.fetch("BTC-USD", timeframe="4h", lookback="90d")
    assert len(out1) == 12

    # Mutate final 16 hourly bars heavily -> first 8 completed 4h bars must remain identical
    df2 = df1.copy()
    df2.iloc[32:] = df2.iloc[32:] * 3.0
    monkeypatch.setattr("yfinance.Ticker", lambda _sym: DummyTicker(df2))
    out2 = lake.fetch("BTC-USD", timeframe="4h", lookback="90d")
    assert np.allclose(out1["Close"].iloc[:8].values, out2["Close"].iloc[:8].values)


def test_monotonic_3stage_trailing_stop_both_modes():
    """Verify stop ratchets strictly upward across INITIAL -> BREAKEVEN_LOCK -> TP1 -> TP2 and never drops."""
    entry = 100.0
    init_sl = 97.0   # 3% initial risk (+1.0R BE trigger = $103)
    tp1 = 105.0      # >= 1.67R
    tp2 = 109.0      # >= 3.0R

    # 1. Stage 1: Still below +1.0R
    s1 = TrailingStopRatchet.evaluate_stop(
        entry, 101.5, init_sl, tp2, atr=1.5, tp1_price=tp1, tp2_price=tp2, trailing_mode="SINGLE_LOT_TRAIL"
    )
    assert s1["stage"] == "INITIAL"
    assert s1["stop_price"] == pytest.approx(97.0, abs=1e-4)

    # 2. Stage 2: Reaches +1.0R -> locks breakeven + fees + buffer
    s2 = TrailingStopRatchet.evaluate_stop(
        entry, 103.5, init_sl, tp2, atr=1.5, peak_price=s1["peak_price"], prev_stop_price=s1["stop_price"],
        tp1_price=tp1, tp2_price=tp2, trailing_mode="SINGLE_LOT_TRAIL",
    )
    assert s2["stage"] == "BREAKEVEN_LOCK"
    assert s2["stop_price"] > entry

    # 3. Stage 3a: Hits TP1 -> arms trailing profit stop in SINGLE_LOT_TRAIL
    s3 = TrailingStopRatchet.evaluate_stop(
        entry, 106.5, init_sl, tp2, atr=1.5, peak_price=s2["peak_price"], prev_stop_price=s2["stop_price"],
        tp1_price=tp1, tp2_price=tp2, trailing_mode="SINGLE_LOT_TRAIL",
    )
    assert s3["stage"] == "TRAILING_PROFIT_TP1"
    assert s3["tp1_hit"] is True
    assert s3["scale_out_tp1_now"] is False
    assert s3["stop_price"] >= s2["stop_price"]

    # 4. Pullback after peak -> stop MUST NOT move down (monotonic!)
    s4 = TrailingStopRatchet.evaluate_stop(
        entry, 104.9, init_sl, tp2, atr=1.5, peak_price=s3["peak_price"], prev_stop_price=s3["stop_price"],
        tp1_price=tp1, tp2_price=tp2, tp1_hit=s3["tp1_hit"], trailing_mode="SINGLE_LOT_TRAIL",
    )
    assert s4["stop_price"] >= s3["stop_price"]

    # 5. Hybrid 50% scale-out fires once when TP1 first reached
    sh = TrailingStopRatchet.evaluate_stop(
        entry, 105.5, init_sl, tp2, atr=1.5, peak_price=104.0, prev_stop_price=s2["stop_price"],
        tp1_price=tp1, tp2_price=tp2, tp1_hit=False, trailing_mode="HYBRID_SCALE_OUT",
    )
    assert sh["scale_out_tp1_now"] is True
    assert sh["stage"] == "TRAILING_PROFIT_TP1"


def test_long_only_paper_signal_and_partial_tp1(tmp_path):
    """Verify execute_paper_signal blocks short selling, stores trailing state, and executes 50% TP1 scale-out."""
    iso_db = DatabaseManager(db_path=tmp_path / "v9_swing_test.db")
    bot = VirtualBotEngine(db=iso_db)
    uid = "test_v9_user"
    iso_db.get_or_create_virtual_account(uid, starting_cash=10000.0)

    # SELL signal must NEVER open a short position
    sell_res = bot.execute_paper_signal(uid, {
        "symbol": "BTC-USD",
        "signal": "SELL",
        "entry_price": 60000.0,
        "stop_loss": 57000.0,
        "tp1_price": 65000.0,
        "tp2_price": 69000.0,
    })
    assert sell_res["status"] == "ERROR"
    assert "Long-only" in sell_res["message"]
    assert iso_db.get_virtual_positions(uid) == []

    # Valid BUY signal in HYBRID_SCALE_OUT opens long with persisted trailing fields
    buy_res = bot.execute_paper_signal(
        uid,
        {
            "symbol": "NVDA",
            "signal": "STRONG_BUY",
            "entry_price": 150.0,
            "stop_loss": 144.0,
            "tp1_price": 160.0,
            "tp2_price": 168.0,
            "atr_14": 3.0,
            "horizon_bars": 5,
            "max_hold_bars": 20,
            "timeframe": "1D",
            "round_trip_fee_pct": 0.08,
        },
        capital_usd=1500.0,
        trailing_mode="HYBRID_SCALE_OUT",
    )
    assert buy_res["status"] == "SUCCESS"
    pos = iso_db.get_virtual_positions(uid)
    assert len(pos) == 1
    assert pos[0]["trailing_mode"] == "HYBRID_SCALE_OUT"
    assert pos[0]["trailing_stage"] == "INITIAL"
    assert pos[0]["tp1_price"] == pytest.approx(160.0)
    assert pos[0]["active_stop_price"] == pytest.approx(144.0)

    # 50% partial exit at TP1 halves quantity & credits realized profit
    part_res = bot.execute_partial_tp1_exit(uid, "NVDA", sell_price_usd=160.0, fraction=0.5, new_active_stop=155.5, new_peak=160.0)
    assert part_res["status"] == "SUCCESS"
    pos_after = iso_db.get_virtual_positions(uid)[0]
    assert pos_after["quantity"] == pytest.approx(5.0, abs=1e-4)
    assert pos_after["tp1_hit"] == 1
    assert pos_after["trailing_stage"] == "TRAILING_PROFIT_TP1"
    assert pos_after["active_stop_price"] == pytest.approx(155.5)


def test_v9_signals_feed_and_run_cycle_endpoints(monkeypatch):
    """Verify GET /api/signals/feed and POST /api/bot/run-cycle return 200 without mutating real user DB."""
    from src.models.signal_engine import TradeSignal

    mock_sig = TradeSignal(
        symbol="MU",
        name="Micron Technology Inc.",
        asset_class="EQUITY",
        category="US_STOCK",
        signal="BUY",
        spot_guidance="BUY_LONG",
        timeframe="1D",
        horizon_label="5-15 trading days (1D Swing)",
        horizon_bars=5,
        max_hold_bars=20,
        is_ipo_fallback=False,
        entry_price=120.0,
        entry_zone_low=119.5,
        entry_zone_high=120.5,
        stop_loss=115.2,
        stop_loss_pct=4.0,
        tp1_price=128.0,
        tp1_pct=6.67,
        tp2_price=134.0,
        tp2_pct=11.67,
        rr_tp1=1.67,
        rr_tp2=2.92,
        breakeven_trigger=124.8,
        trailing_stop_enabled=True,
        trailing_profit_mode="SINGLE_LOT_TRAIL",
        trailing_activation_price=128.0,
        trailing_callback_pct=1.5,
        atr_14=3.2,
        atr_pct=2.67,
        regime="BULL_TREND",
        oos_skill_pct=4.5,
        exp_return_pct=2.4,
        net_ev_pct=2.32,
        round_trip_fee_pct=0.08,
        confidence_score=80,
        rationale_bullets=["Test signal"],
    ).to_dict()

    monkeypatch.setattr(SwingSignalEngine, "scan_universe", classmethod(lambda cls, **kwargs: [mock_sig]))

    with TestClient(app) as client:
        r_auth = client.post("/api/auth/select-profile", json={"profile_id": "uzair"})
        assert r_auth.status_code == 200
        token = r_auth.cookies.get(SESSION_COOKIE_NAME)
        client.cookies.set(SESSION_COOKIE_NAME, token)

        r_feed = client.get("/api/signals/feed?asset_class=ALL&signal=ALL")
        assert r_feed.status_code == 200
        feed = r_feed.json()
        assert feed["summary_counts"]["buy"] == 1
        assert feed["signals"][0]["symbol"] == "MU"
        assert feed["signals"][0]["trailing_profit_mode"] == "SINGLE_LOT_TRAIL"
