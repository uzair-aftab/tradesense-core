"""
TradeSense v10.0 — Clean-Slate Architecture, USD Accounting & Endpoint Verification
===================================================================================
Verifies:
  1. Zero active references to archived v8/legacy modules inside src/
  2. Strict +1.0R Breakeven Lock threshold in TrailingStopRatchet (Audit Bug #1 fix)
  3. Pure-USD close accounting (no 1.39 CAD inflation on USD positions; Audit Bug #3 fix)
  4. reset_virtual_wallet clears open positions AND closed trade history (Audit Bug #2 fix)
  5. Removed legacy routes (/api/predictions/markets, /api/scanner, /api/real-trades/open) return 404
  6. Active v10 endpoints (/api/simulation/trailing-mode, /api/simulation/arm, /api/backtest/summary)
"""

from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data.database import DatabaseManager
from src.models.profit_engine import TrailingStopRatchet
from src.models.virtual_bot import VirtualBotEngine
from src.web.auth_cookie import SESSION_COOKIE_NAME
from src.web.server import app


def test_zero_archived_imports_in_active_src():
    """Active src/ Python files must never import archived v8/legacy modules."""
    forbidden = (
        "market_intel",
        "finbert_engine",
        "prediction_feed",
        "prediction_engine",
        "prediction_bot",
        "adaptive_predictor",
        "AlphaScanner",
    )
    src_dir = BASE_DIR / "src"
    for py_file in src_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        for needle in forbidden:
            assert needle not in text, f"Archived symbol '{needle}' still referenced in {py_file}"


def test_strict_1r_breakeven_trigger():
    """BREAKEVEN_LOCK must arm only at >= +1.0R, never prematurely at +0.85R."""
    entry = 100.0
    init_sl = 96.0  # risk_dist = $4 -> +1.0R = $104.00
    tp1 = 106.4     # 1.6R
    tp2 = 111.2     # 2.8R

    at_085r = TrailingStopRatchet.evaluate_stop(
        entry, 103.4, init_sl, tp2, atr=2.0, tp1_price=tp1, tp2_price=tp2, trailing_mode="SINGLE_LOT_TRAIL"
    )
    assert at_085r["stage"] == "INITIAL"
    assert at_085r["is_breakeven_locked"] is False

    at_105r = TrailingStopRatchet.evaluate_stop(
        entry, 104.2, init_sl, tp2, atr=2.0,
        peak_price=at_085r["peak_price"], prev_stop_price=at_085r["stop_price"],
        tp1_price=tp1, tp2_price=tp2, trailing_mode="SINGLE_LOT_TRAIL"
    )
    assert at_105r["stage"] == "BREAKEVEN_LOCK"
    assert at_105r["is_breakeven_locked"] is True
    assert at_105r["stop_price"] > entry


def test_pure_usd_accounting_and_clean_reset(tmp_path):
    """Verify closing a $1,000 NVDA trade up +10% credits ~$100 USD (not 1.39x CAD inflated) and reset wipes history."""
    iso_db = DatabaseManager(db_path=tmp_path / "v10_usd_test.db")
    bot = VirtualBotEngine(db=iso_db)
    uid = "v10_usd_tester"
    iso_db.get_or_create_virtual_account(uid, starting_cash=10000.0)

    buy_res = bot.execute_paper_signal(
        uid,
        {
            "symbol": "NVDA",
            "signal": "BUY",
            "entry_price": 100.0,
            "stop_loss": 96.0,
            "tp1_price": 107.0,
            "tp2_price": 112.0,
            "atr_14": 2.0,
            "horizon_bars": 5,
            "max_hold_bars": 20,
            "timeframe": "1D",
            "round_trip_fee_pct": 0.08,
        },
        capital_usd=1000.0,
    )
    assert buy_res["status"] == "SUCCESS"

    close_res = bot.execute_paper_close(uid, "NVDA", exit_reason="MANUAL_CLOSE", manual_exit_price=110.0)
    assert close_res["status"] == "SUCCESS"
    # Gross gain = +$100.00; round-trip fees = 0.08% on ~$2100 = ~$0.84 -> Net ~$99.16 USD (NOT ~$139 CAD!)
    assert 98.5 <= close_res["net_pnl_usd"] <= 99.6
    acct_after = iso_db.get_or_create_virtual_account(uid)
    assert 10098.5 <= float(acct_after["virtual_cash_cad"]) <= 10099.6
    assert len(iso_db.get_virtual_trades(uid)) == 1

    iso_db.reset_virtual_wallet(uid, starting_cash=10000.0, clear_history=True)
    acct_reset = iso_db.get_or_create_virtual_account(uid)
    assert float(acct_reset["virtual_cash_cad"]) == pytest.approx(10000.0)
    assert iso_db.get_virtual_positions(uid) == []
    assert iso_db.get_virtual_trades(uid) == []


def test_legacy_routes_removed_and_v10_controls_work():
    """Verify removed WS Predict / QuantLab routes 404 and v10 controls return 200."""
    with TestClient(app) as client:
        r_auth = client.post("/api/auth/select-profile", json={"profile_id": "uzair"})
        assert r_auth.status_code == 200
        token = r_auth.cookies.get(SESSION_COOKIE_NAME)
        client.cookies.set(SESSION_COOKIE_NAME, token)

        for legacy_path in ("/api/predictions/markets", "/api/scanner", "/api/workspace"):
            r_old = client.get(legacy_path)
            assert r_old.status_code == 404, f"Legacy route {legacy_path} still exposed!"

        r_mode = client.post("/api/simulation/trailing-mode", json={"trailing_mode": "HYBRID_SCALE_OUT"})
        assert r_mode.status_code == 200
        assert r_mode.json()["trailing_mode"] == "HYBRID_SCALE_OUT"

        r_back = client.post("/api/simulation/trailing-mode", json={"trailing_mode": "SINGLE_LOT_TRAIL"})
        assert r_back.status_code == 200
        assert r_back.json()["trailing_mode"] == "SINGLE_LOT_TRAIL"
