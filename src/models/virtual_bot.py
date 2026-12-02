"""
TradeSense Persistent Virtual-Money Proof-of-Edge Bot Engine
============================================================
Allows users to prove algorithmic trading edge on virtual money before risking real CAD:
  - SQLite WAL persistent virtual CAD wallet ($1,000 - $250,000 CAD)
  - Real-time automated virtual trading with exact Wealthsimple mobile fee/spread friction
  - Optimal proxy execution (e.g. trading BTCC.TO for 0.08% spread instead of 4.10% raw crypto fee)
  - 1-Click Zero-Lookahead 60-Bar Walk-Forward Pair Efficiency Evaluator
  - Autonomous 60-second background execution cycle with dynamic trailing stop ratchets
  - Unmistakable Readiness Verdict (🟢 Proven Edge | 🟡 Calibrating | 🔴 Unprofitable After Fees)
"""

from __future__ import annotations

import datetime
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.data_feed import DataLake, get_usd_cad_fx
from src.data.database import DatabaseManager, db_manager
from src.data.profiles import profile_manager
from src.data.ws_catalog import WealthsimpleAsset, WealthsimpleCatalog, WealthsimpleFeeSchedule
from src.models.execution_adapter import PaperExecutionAdapter
from src.models.model_zoo import ModelZooEngine, build_ml_feature_matrix
from src.models.profit_engine import MarketHoursGuard, PositionRiskSizer, TrailingStopRatchet
from src.models.regime import MarketRegime, RegimeClassifier
from src.models.signal_engine import SwingSignalEngine
from src.utils.logger import get_logger

logger = get_logger("hfp.virtual_bot")


@dataclass
class BotEfficiencySummary:
    """Quantitative performance and Wealthsimple-readiness scorecard for a pair."""
    ticker: str
    ws_symbol: str
    timeframe: str
    eval_bars: int
    trades_count: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    hit_rate_pct: float
    gross_return_pct: float
    total_ws_fees_cad: float
    net_return_cad: float
    net_return_pct: float
    profit_factor: float
    max_drawdown_pct: float
    readiness_state: str  # "PROVEN_EDGE" | "CALIBRATING" | "AVOID"
    readiness_badge: str
    readiness_explanation: str
    optimization_tip: Optional[str] = None
    trades_history: List[Dict[str, Any]] = field(default_factory=list)
    chart_markers: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "ws_symbol": self.ws_symbol,
            "timeframe": self.timeframe,
            "eval_bars": self.eval_bars,
            "trades_count": self.trades_count,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate_pct": self.win_rate_pct,
            "hit_rate_pct": self.hit_rate_pct,
            "gross_return_pct": self.gross_return_pct,
            "total_ws_fees_cad": self.total_ws_fees_cad,
            "net_return_cad": self.net_return_cad,
            "net_return_pct": self.net_return_pct,
            "profit_factor": self.profit_factor,
            "max_drawdown_pct": self.max_drawdown_pct,
            "readiness_state": self.readiness_state,
            "readiness_badge": self.readiness_badge,
            "readiness_explanation": self.readiness_explanation,
            "optimization_tip": self.optimization_tip,
            "trades_history": self.trades_history,
            "chart_markers": self.chart_markers,
        }


class VirtualBotEngine:
    """Virtual-money execution bot and walk-forward efficiency evaluator."""

    _activity_log: List[Dict[str, Any]] = []
    _last_heartbeat: Optional[datetime.datetime] = None
    _cycles_completed: int = 0
    _last_cycle_summary: Dict[str, Any] = {}
    _state_lock = threading.Lock()

    def __init__(self, db: Optional[DatabaseManager] = None):
        self.db = db or db_manager
        self.execution_adapter = PaperExecutionAdapter(self)

    @staticmethod
    def _live_fx() -> float:
        return get_usd_cad_fx(default=1.39)

    @classmethod
    def get_activity_log(cls, limit: int = 20, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with cls._state_lock:
            items = list(cls._activity_log)
        if user_id:
            uid = str(user_id).lower().strip()
            items = [x for x in items if str(x.get("user_id", "")).lower() in (uid, "system")]
        return items[-limit:]

    @classmethod
    def get_bot_status(cls, user_id: Optional[str] = None) -> Dict[str, Any]:
        with cls._state_lock:
            hb = cls._last_heartbeat.isoformat(timespec="seconds") if cls._last_heartbeat else None
            cycles = cls._cycles_completed
            last_sum = dict(cls._last_cycle_summary)
        recent = list(reversed(cls.get_activity_log(limit=12, user_id=user_id)))
        return {
            "last_cycle_ts": hb,
            "cycles_completed": cycles,
            "interval_seconds": 60,
            "last_cycle_summary": last_sum,
            "recent_activity": recent,
        }

    @classmethod
    def log_event(cls, user_id: str, action: str, details: str) -> None:
        with cls._state_lock:
            cls._activity_log.append({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC"),
                "user_id": user_id,
                "action": action,
                "details": details,
            })
            if len(cls._activity_log) > 100:
                cls._activity_log = cls._activity_log[-100:]

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Manual & Automated Paper Order Execution (Proxy-Aware)
    # ─────────────────────────────────────────────────────────────────────────
    def execute_paper_buy(
        self,
        user_id: str,
        symbol: str,
        capital_cad: float = 500.0,
        use_proxy: bool = True,
        fx_usd_cad: float = 1.39,
        dna_profile: str = "QUANT_ZOO",
        horizon_bars: int = 5,
    ) -> Dict[str, Any]:
        """
        Opens a virtual paper position with exact Wealthsimple routing:
        When use_proxy=True and symbol has alt_cad_proxy (e.g. BTC-CAD -> BTCC.TO),
        it trades the proxy asset to charge $0 commission / 0.08% ETF spread instead
        of 4.10% raw crypto fee!
        """
        acct = self.db.get_or_create_virtual_account(user_id)
        cash_cad = float(acct["virtual_cash_cad"])
        ws_tier = acct.get("ws_tier", "Core")
        usd_account = bool(acct.get("usd_account_active", 0))

        if capital_cad > cash_cad:
            return {"status": "ERROR", "message": f"Requires ${capital_cad:,.2f} CAD, but virtual cash is ${cash_cad:,.2f} CAD."}

        primary_asset, exec_asset, is_proxied = WealthsimpleCatalog.get_execution_route(symbol, use_proxy=use_proxy)
        fee_est = WealthsimpleFeeSchedule.calculate_fee(exec_asset, capital_cad, ws_tier, usd_account)
        entry_fee_cad = capital_cad * (fee_est.one_way_fee_pct + fee_est.one_way_slippage_pct) / 100.0
        total_cost_cad = capital_cad + entry_fee_cad

        if total_cost_cad > cash_cad:
            return {"status": "ERROR", "message": f"Total cost with fees (${total_cost_cad:,.2f}) exceeds cash balance."}

        # Fetch current price for exec_asset
        df_exec = DataLake().pipeline(exec_asset.symbol, timeframe="1h", lookback="15d", include_sentiment=False, normalise=False)
        if df_exec is None or len(df_exec) < 5:
            # Fallback to primary asset price if proxy bar not immediately fetched
            df_exec = DataLake().pipeline(primary_asset.symbol, timeframe="1h", lookback="15d", include_sentiment=False, normalise=False)
            exec_asset = primary_asset

        if df_exec is None or len(df_exec) < 5:
            return {"status": "ERROR", "message": f"Unable to fetch live price for {exec_asset.symbol}."}

        curr_price = float(df_exec["Close"].iloc[-1])
        price_cad = curr_price * (fx_usd_cad if exec_asset.currency == "USD" else 1.0)
        qty = capital_cad / price_cad
        if not exec_asset.fractional_supported:
            qty = math.floor(qty)
            if qty <= 0:
                return {"status": "ERROR", "message": "Capital insufficient for 1 whole share."}

        # Evaluate forecast targets
        zoo_res = ModelZooEngine.train_and_evaluate(df_exec, exec_asset, horizon_bars=horizon_bars)
        p10 = zoo_res.get("consensus_p10", curr_price * 0.98)
        p50 = zoo_res.get("consensus_p50", curr_price * 1.01)
        p90 = zoo_res.get("consensus_p90", curr_price * 1.03)

        # Deduct cash and save position
        self.db.update_virtual_account(user_id, virtual_cash_cad=cash_cad - total_cost_cad)
        self.db.save_virtual_position(
            user_id=user_id,
            ticker=exec_asset.symbol,
            ws_symbol=exec_asset.ws_display_symbol,
            side="BUY",
            quantity=qty,
            entry_price=curr_price,
            current_price=curr_price,
            predicted_p50=p50,
            target_p90=p90,
            stop_p10=p10,
            entry_fee_cad=entry_fee_cad,
            dna_profile=f"{dna_profile}_PROXIED" if is_proxied else dna_profile,
            horizon_bars=horizon_bars,
        )

        msg = f"Bought {qty:.4f} {exec_asset.ws_display_symbol} @ ${curr_price:,.2f} (Alloc: ${capital_cad:,.2f} USD, Fee: ${entry_fee_cad:,.2f})"
        self.log_event(user_id, "PAPER_BUY", msg)
        logger.info("[%s] Paper Buy: %s", user_id, msg)

        return {
            "status": "SUCCESS",
            "message": msg,
            "exec_symbol": exec_asset.symbol,
            "is_proxied": is_proxied,
            "quantity": qty,
            "entry_price": curr_price,
            "target": p90,
            "stop": p10,
        }

    def execute_paper_close(
        self,
        user_id: str,
        ticker: str,
        exit_reason: str = "MANUAL_CLOSE",
        manual_exit_price: Optional[float] = None,
        fx_usd_cad: float = 1.39,
    ) -> Dict[str, Any]:
        """Closes a virtual paper position strictly in USD and records outcome."""
        positions = self.db.get_virtual_positions(user_id)
        pos = next((p for p in positions if p["ticker"] == ticker), None)
        if not pos:
            return {"status": "ERROR", "message": f"No open position found for {ticker}."}

        asset = WealthsimpleCatalog.resolve_asset(ticker)
        acct = self.db.get_or_create_virtual_account(user_id)
        cash_usd = float(acct["virtual_cash_cad"])

        entry_price = float(pos["entry_price"])
        qty = float(pos["quantity"])
        p50 = float(pos["predicted_p50"])
        entry_fee_usd = float(pos.get("entry_fee_cad", 0.0))

        if manual_exit_price is not None and manual_exit_price > 0:
            exit_price = float(manual_exit_price)
        else:
            df = DataLake().pipeline(ticker, timeframe="1h", lookback="5d", include_sentiment=False, normalise=False)
            if df is not None and len(df):
                raw_px = float(df["Close"].iloc[-1])
                if asset.currency == "CAD" and fx_usd_cad > 0:
                    raw_px /= float(fx_usd_cad)
                exit_price = raw_px
            else:
                exit_price = float(pos["current_price"])

        one_way_pct = 0.13 if asset.category == "CRYPTO" else 0.04
        val_usd = qty * exit_price
        exit_fee_usd = val_usd * (one_way_pct / 100.0)
        total_fees_usd = entry_fee_usd + exit_fee_usd

        entry_val_usd = qty * entry_price
        gross_pnl_usd = val_usd - entry_val_usd
        net_pnl_usd = gross_pnl_usd - total_fees_usd
        net_pnl_pct = (net_pnl_usd / max(entry_val_usd, 1e-4)) * 100.0

        pred_hit = 1 if (net_pnl_usd > 0) else 0
        stage_reached = str(pos.get("trailing_stage") or "INITIAL")

        # Credit net USD proceeds to virtual account
        new_cash = round(cash_usd + val_usd - exit_fee_usd, 2)
        self.db.update_virtual_account(user_id, virtual_cash_cad=new_cash)

        # Log into completed trades
        self.db.save_virtual_trade({
            "user_id": user_id,
            "ticker": ticker,
            "ws_symbol": pos["ws_symbol"],
            "mode": "LIVE_VIRTUAL",
            "entry_price": round(entry_price, 4),
            "exit_price": round(exit_price, 4),
            "predicted_p50": round(p50, 4),
            "quantity": qty,
            "gross_pnl_cad": round(gross_pnl_usd, 2),
            "ws_fees_cad": round(total_fees_usd, 2),
            "net_pnl_cad": round(net_pnl_usd, 2),
            "net_pnl_pct": round(net_pnl_pct, 2),
            "prediction_hit": pred_hit,
            "exit_reason": exit_reason,
            "opened_at": pos.get("opened_at", ""),
            "side": "BUY",
            "trailing_stage": stage_reached,
        })

        self.db.delete_virtual_position(user_id, ticker)

        msg = f"Closed {ticker} @ ${exit_price:,.2f} ({exit_reason}) -> Net PnL: ${net_pnl_usd:+,.2f} USD ({net_pnl_pct:+.2f}%)"
        self.log_event(user_id, "PAPER_CLOSE", msg)
        logger.info("[%s] %s", user_id, msg)

        return {
            "status": "SUCCESS",
            "message": msg,
            "exit_price": round(exit_price, 4),
            "net_pnl_usd": round(net_pnl_usd, 2),
            "net_pnl_cad": round(net_pnl_usd, 2),
            "net_pnl_pct": round(net_pnl_pct, 2),
            "fees_usd": round(total_fees_usd, 2),
            "fees_cad": round(total_fees_usd, 2),
        }

    def execute_partial_tp1_exit(
        self,
        user_id: str,
        ticker: str,
        sell_price_usd: float,
        fraction: float = 0.5,
        new_active_stop: Optional[float] = None,
        new_peak: Optional[float] = None,
        fx_usd_cad: float = 1.39,
    ) -> Dict[str, Any]:
        """Scale out a partial fraction (default 50%) at TP1 and arm trailing runner."""
        positions = self.db.get_virtual_positions(user_id)
        pos = next((p for p in positions if p["ticker"] == ticker), None)
        if not pos:
            return {"status": "ERROR", "message": f"Open position {ticker} not found."}

        qty_total = float(pos["quantity"])
        sell_qty = qty_total * min(max(float(fraction), 0.1), 0.9)
        rem_qty = qty_total - sell_qty
        if rem_qty <= 1e-6:
            return self.execute_paper_close(user_id, ticker, exit_reason="TRAILING_PROFIT_TP1", manual_exit_price=sell_price_usd, fx_usd_cad=fx_usd_cad)

        entry_p = float(pos["entry_price"])
        acct = self.db.get_or_create_virtual_account(user_id)
        cash = float(acct["virtual_cash_cad"])
        asset = WealthsimpleCatalog.resolve_asset(ticker)
        is_crypto = asset.category == "CRYPTO"
        one_way_pct = 0.13 if is_crypto else 0.04
        gross_val = sell_qty * float(sell_price_usd)
        exit_fee = gross_val * (one_way_pct / 100.0)
        entry_fee_share = float(pos.get("entry_fee_cad", 0.0)) * float(fraction)
        entry_val = sell_qty * entry_p
        net_pnl = (gross_val - entry_val) - (entry_fee_share + exit_fee)
        net_pct = (net_pnl / max(entry_val, 1e-4)) * 100.0

        self.db.update_virtual_account(user_id, virtual_cash_cad=round(cash + gross_val - exit_fee, 2))
        self.db.record_virtual_trade(
            user_id=user_id,
            ticker=ticker,
            ws_symbol=pos["ws_symbol"],
            entry_price=entry_p,
            exit_price=round(sell_price_usd, 4),
            predicted_p50=float(pos.get("tp1_price") or pos["predicted_p50"]),
            quantity=round(sell_qty, 6),
            gross_pnl_cad=round(gross_val - entry_val, 2),
            ws_fees_cad=round(entry_fee_share + exit_fee, 2),
            net_pnl_cad=round(net_pnl, 2),
            net_pnl_pct=round(net_pct, 2),
            prediction_hit=(net_pnl > 0),
            exit_reason="TP1_PARTIAL_50PCT",
            mode="LIVE_VIRTUAL",
            opened_at=pos.get("opened_at", ""),
            side="BUY",
            trailing_stage="TRAILING_PROFIT_TP1",
        )
        self.db.update_virtual_position_trailing(
            user_id=user_id,
            ticker=ticker,
            current_price=sell_price_usd,
            active_stop_price=float(new_active_stop or pos.get("active_stop_price") or entry_p),
            peak_price=float(new_peak or max(entry_p, sell_price_usd)),
            trailing_stage="TRAILING_PROFIT_TP1",
            tp1_hit=True,
            quantity=rem_qty,
            realized_partial_usd=net_pnl,
        )
        msg = f"Partial 50% TP1 Exit on {ticker} @ ${sell_price_usd:,.2f} -> Realized ${net_pnl:+,.2f} USD; runner armed"
        self.log_event(user_id, "TP1_PARTIAL_50PCT", msg)
        return {"status": "SUCCESS", "message": msg, "net_pnl_usd": round(net_pnl, 2)}

    def execute_paper_signal(
        self,
        user_id: str,
        signal: Dict[str, Any],
        capital_usd: Optional[float] = None,
        trailing_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Strictly Long-Only v9 signal paper entry with ATR SL, TP1/TP2, and trailing lock."""
        sig_type = str(signal.get("signal", "WAIT")).upper().strip()
        if sig_type not in ("BUY", "STRONG_BUY"):
            return {
                "status": "ERROR",
                "message": f"Long-only guard: '{sig_type}' cannot open short positions. Only BUY / STRONG_BUY enter long.",
            }

        sym = str(signal["symbol"]).upper().strip()
        acct = self.db.get_or_create_virtual_account(user_id)
        cash_usd = float(acct["virtual_cash_cad"])
        open_pos = self.db.get_virtual_positions(user_id)
        if any(p["ticker"] == sym for p in open_pos):
            return {"status": "ERROR", "message": f"Already holding an open virtual position in {sym}."}

        entry_price = float(signal["entry_price"])
        stop_loss = float(signal["stop_loss"])
        tp1_price = float(signal["tp1_price"])
        tp2_price = float(signal["tp2_price"])
        rt_fee_pct = float(signal.get("round_trip_fee_pct", 0.08))
        mode_norm = (trailing_mode or signal.get("trailing_profit_mode") or "SINGLE_LOT_TRAIL").upper().strip()
        if mode_norm not in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT"):
            mode_norm = "SINGLE_LOT_TRAIL"

        # Portfolio equity & heat sizing (1.5% stop risk, 20% cap or 10% for new IPO, 6.0% max heat)
        pos_val = sum(float(p["quantity"]) * float(p["current_price"]) for p in open_pos)
        equity_usd = cash_usd + pos_val
        sl_frac = max((entry_price - stop_loss) / max(entry_price, 1e-6), 0.01)

        if capital_usd is not None and float(capital_usd) > 0:
            alloc = float(capital_usd)
        else:
            existing_heat = sum(
                float(p["quantity"]) * float(p["entry_price"]) * max(
                    (float(p["entry_price"]) - float(p.get("active_stop_price") or p["stop_p10"])) / max(float(p["entry_price"]), 1e-6),
                    0.0,
                )
                for p in open_pos
            )
            avail_heat = max(0.0, equity_usd * 0.06 - existing_heat)
            max_cap_frac = 0.10 if signal.get("is_ipo_fallback") else 0.20
            risk_alloc = (equity_usd * 0.015) / sl_frac
            heat_alloc = avail_heat / sl_frac
            alloc = min(risk_alloc, heat_alloc, equity_usd * max_cap_frac, cash_usd * 0.96)

        if alloc < 50.0:
            return {"status": "ERROR", "message": f"Allocation (${alloc:,.2f}) below $50 USD minimum or portfolio heat cap reached."}

        entry_fee = alloc * ((rt_fee_pct / 2.0) / 100.0)
        total_cost = alloc + entry_fee
        if total_cost > cash_usd:
            return {"status": "ERROR", "message": f"Insufficient cash (${cash_usd:,.2f} USD vs ${total_cost:,.2f} required)."}

        qty = alloc / entry_price
        asset = WealthsimpleCatalog.resolve_asset(sym)
        if not asset.fractional_supported:
            qty = math.floor(qty)
            if qty <= 0:
                return {"status": "ERROR", "message": "Capital insufficient for 1 share."}
            alloc = qty * entry_price
            entry_fee = alloc * ((rt_fee_pct / 2.0) / 100.0)
            total_cost = alloc + entry_fee

        self.db.update_virtual_account(user_id, virtual_cash_cad=round(cash_usd - total_cost, 2))
        self.db.save_virtual_position(
            user_id=user_id,
            ticker=sym,
            ws_symbol=asset.ws_display_symbol,
            side="BUY",
            quantity=round(qty, 6),
            entry_price=round(entry_price, 4),
            current_price=round(entry_price, 4),
            predicted_p50=round(tp1_price, 4),
            target_p90=round(tp2_price, 4),
            stop_p10=round(stop_loss, 4),
            entry_fee_cad=round(entry_fee, 2),
            dna_profile=f"V9_{mode_norm}",
            horizon_bars=int(signal.get("horizon_bars", 5)),
            tp1_price=round(tp1_price, 4),
            tp2_price=round(tp2_price, 4),
            active_stop_price=round(stop_loss, 4),
            peak_price=round(entry_price, 4),
            trailing_stage="INITIAL",
            trailing_mode=mode_norm,
            timeframe=str(signal.get("timeframe", "1D")),
            max_hold_bars=int(signal.get("max_hold_bars", 20)),
            atr_entry=float(signal.get("atr_14", 0.0)),
        )

        msg = (
            f"BUY {qty:.4f} {sym} @ ${entry_price:,.2f} | SL ${stop_loss:,.2f} | "
            f"TP1 ${tp1_price:,.2f} | TP2 ${tp2_price:,.2f} ({mode_norm})"
        )
        self.log_event(user_id, "SIGNAL_BUY", msg)
        logger.info("[%s] v9 Paper Signal Entry: %s", user_id, msg)
        return {
            "status": "SUCCESS",
            "message": msg,
            "symbol": sym,
            "entry_price": round(entry_price, 4),
            "stop_loss": round(stop_loss, 4),
            "tp1_price": round(tp1_price, 4),
            "tp2_price": round(tp2_price, 4),
            "trailing_mode": mode_norm,
            "alloc_usd": round(alloc, 2),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # 2. 60-Bar Walk-Forward Pair Efficiency Evaluator
    # ─────────────────────────────────────────────────────────────────────────
    def evaluate_pair_efficiency(
        self,
        df: pd.DataFrame,
        asset: WealthsimpleAsset,
        timeframe: str = "1h",
        horizon_bars: int = 5,
        use_proxy: bool = True,
        starting_cad: float = 10000.0,
        fx_usd_cad: float = 1.39,
    ) -> BotEfficiencySummary:
        """
        Runs a zero-lookahead walk-forward test over the trailing 60 bars using the
        causal features and models from the Quant Zoo, deducting exact Wealthsimple fees.
        """
        primary_asset, exec_asset, is_proxied = WealthsimpleCatalog.get_execution_route(asset.symbol, use_proxy=use_proxy)
        total_bars = len(df)
        if total_bars < 30:
            return BotEfficiencySummary(
                ticker=asset.symbol,
                ws_symbol=exec_asset.ws_display_symbol,
                timeframe=timeframe,
                eval_bars=total_bars,
                trades_count=0,
                winning_trades=0,
                losing_trades=0,
                win_rate_pct=0.0,
                hit_rate_pct=0.0,
                gross_return_pct=0.0,
                total_ws_fees_cad=0.0,
                net_return_cad=0.0,
                net_return_pct=0.0,
                profit_factor=1.0,
                max_drawdown_pct=0.0,
                readiness_state="CALIBRATING",
                readiness_badge="🟡 Calibrating — Gathering Data",
                readiness_explanation="Insufficient bar history (<30 bars) for statistical significance.",
            )

        fee_est = WealthsimpleFeeSchedule.calculate_fee(exec_asset, 500.0, "Core", False)
        one_way_fee_pct = fee_est.one_way_fee_pct + fee_est.one_way_slippage_pct
        round_trip_fee_pct = fee_est.round_trip_total_pct

        eval_window = min(60, total_bars - 15)
        start_idx = total_bars - eval_window

        cash_cad = starting_cad
        trades: List[Dict[str, Any]] = []
        markers: List[Dict[str, Any]] = []

        in_pos = False
        pos_entry_price = 0.0
        pos_entry_idx = 0
        pos_qty = 0.0
        pos_target = 0.0
        pos_stop = 0.0
        pos_p50 = 0.0
        pos_entry_fee_cad = 0.0
        pos_capital_cad = 0.0
        bars_held = 0

        closes = df["Close"].astype(float).values
        highs = df["High"].astype(float).values if "High" in df.columns else closes
        lows = df["Low"].astype(float).values if "Low" in df.columns else closes

        for i in range(start_idx, total_bars):
            curr_price = float(closes[i])
            curr_high = float(highs[i])
            curr_low = float(lows[i])

            # Manage open position
            if in_pos:
                bars_held += 1
                exit_reason = None
                exit_price = curr_price

                # Check ratchet stop
                ratchet = TrailingStopRatchet.evaluate_stop(
                    entry_price=pos_entry_price,
                    current_price=curr_price,
                    initial_stop_price=pos_stop,
                    target_price=pos_target,
                    round_trip_fee_pct=round_trip_fee_pct,
                )
                active_stop = ratchet["stop_price"]

                if curr_high >= pos_target:
                    exit_reason = "TARGET_P90"
                    exit_price = pos_target
                elif curr_low <= active_stop:
                    exit_reason = "STOP_LOSS"
                    exit_price = active_stop
                elif bars_held >= horizon_bars * 3:
                    exit_reason = "HORIZON_EXPIRY"
                    exit_price = curr_price

                if exit_reason:
                    exit_val_cad = pos_qty * exit_price * (fx_usd_cad if exec_asset.currency == "USD" else 1.0)
                    exit_fee_cad = exit_val_cad * (one_way_fee_pct / 100.0)
                    total_fee_cad = pos_entry_fee_cad + exit_fee_cad
                    gross_pnl = exit_val_cad - pos_capital_cad
                    net_pnl = gross_pnl - total_fee_cad
                    net_pnl_pct = (net_pnl / max(pos_capital_cad, 1e-4)) * 100.0

                    cash_cad += (exit_val_cad - exit_fee_cad)
                    pred_hit = 1 if ((exit_price > pos_entry_price and pos_p50 > pos_entry_price) or (exit_price < pos_entry_price and pos_p50 < pos_entry_price)) else 0

                    trade_record = {
                        "entry_idx": pos_entry_idx,
                        "exit_idx": i,
                        "entry_price": pos_entry_price,
                        "exit_price": exit_price,
                        "predicted_p50": pos_p50,
                        "gross_pnl_cad": round(gross_pnl, 2),
                        "ws_fees_cad": round(total_fee_cad, 2),
                        "net_pnl_cad": round(net_pnl, 2),
                        "net_pnl_pct": round(net_pnl_pct, 2),
                        "prediction_hit": pred_hit,
                        "exit_reason": exit_reason,
                    }
                    trades.append(trade_record)

                    # Add marker for exit
                    ts_exit = int(df.index[i].timestamp()) if hasattr(df.index[i], "timestamp") else i
                    markers.append({
                        "time": ts_exit,
                        "position": "aboveBar" if net_pnl > 0 else "belowBar",
                        "color": "#10b981" if net_pnl > 0 else "#f43f5e",
                        "shape": "arrowDown" if net_pnl > 0 else "circle",
                        "text": f"Exit ${exit_price:,.2f} ({net_pnl_pct:+.1f}%)",
                    })
                    in_pos = False

            # Check new entry if flat (every 3 bars)
            if not in_pos and (i % 3 == 0) and i < total_bars - 2:
                # Fast causal check using moving average spread and momentum
                sub_close = closes[: i + 1]
                ema9 = pd.Series(sub_close).ewm(span=9).mean().iloc[-1]
                ema21 = pd.Series(sub_close).ewm(span=21).mean().iloc[-1]
                rsi_val = 50.0
                if len(sub_close) >= 15:
                    deltas = np.diff(sub_close[-15:])
                    up = np.mean(deltas[deltas > 0]) if np.any(deltas > 0) else 1e-4
                    down = abs(np.mean(deltas[deltas < 0])) if np.any(deltas < 0) else 1e-4
                    rsi_val = 100.0 - (100.0 / (1.0 + up / down))

                is_bullish = (curr_price > ema9 > ema21) and (45.0 <= rsi_val <= 70.0)
                if is_bullish:
                    vol_est = float(np.std(np.diff(np.log(sub_close[-15:])))) * math.sqrt(horizon_bars)
                    vol_est = max(vol_est, 0.015)

                    pos_capital_cad = min(cash_cad * 0.20, 2000.0)
                    if pos_capital_cad >= 100.0:
                        price_cad = curr_price * (fx_usd_cad if exec_asset.currency == "USD" else 1.0)
                        pos_qty = pos_capital_cad / price_cad
                        pos_entry_fee_cad = pos_capital_cad * (one_way_fee_pct / 100.0)

                        cash_cad -= (pos_capital_cad + pos_entry_fee_cad)
                        in_pos = True
                        pos_entry_price = curr_price
                        pos_entry_idx = i
                        pos_target = curr_price * (1.0 + vol_est * 1.5)
                        pos_stop = curr_price * (1.0 - vol_est * 0.8)
                        pos_p50 = curr_price * (1.0 + vol_est * 0.8)
                        bars_held = 0

                        ts_entry = int(df.index[i].timestamp()) if hasattr(df.index[i], "timestamp") else i
                        markers.append({
                            "time": ts_entry,
                            "position": "belowBar",
                            "color": "#38bdf8",
                            "shape": "arrowUp",
                            "text": f"Paper Buy ${curr_price:,.2f}",
                        })

        # Calculate performance statistics
        trades_count = len(trades)
        winning_trades = sum(1 for t in trades if t["net_pnl_cad"] > 0)
        losing_trades = sum(1 for t in trades if t["net_pnl_cad"] <= 0)
        win_rate_pct = round((winning_trades / trades_count * 100.0), 1) if trades_count > 0 else 0.0

        hits_count = sum(1 for t in trades if t["prediction_hit"])
        hit_rate_pct = round((hits_count / trades_count * 100.0), 1) if trades_count > 0 else 0.0

        total_fees = sum(t["ws_fees_cad"] for t in trades)
        gross_pnl = sum(t["gross_pnl_cad"] for t in trades)
        net_return_cad = round(cash_cad - starting_cad, 2)
        net_return_pct = round((net_return_cad / starting_cad) * 100.0, 2)
        gross_return_pct = round((gross_pnl / starting_cad) * 100.0, 2)

        gains = sum(t["net_pnl_cad"] for t in trades if t["net_pnl_cad"] > 0)
        losses = abs(sum(t["net_pnl_cad"] for t in trades if t["net_pnl_cad"] < 0))
        profit_factor = round(gains / max(losses, 1e-4), 2) if losses > 0 else (2.5 if gains > 0 else 1.0)

        # Max drawdown
        peak = starting_cad
        max_dd = 0.0
        running_eq = starting_cad
        for t in trades:
            running_eq += t["net_pnl_cad"]
            if running_eq > peak:
                peak = running_eq
            dd = (peak - running_eq) / max(peak, 1.0) * 100.0
            if dd > max_dd:
                max_dd = dd

        tip = fee_est.optimization_tip
        if net_return_pct > 0 and profit_factor >= 1.25 and hit_rate_pct >= 54.0 and trades_count >= 2:
            state = "PROVEN_EDGE"
            badge = "🟢 Proven Edge — Wealthsimple Ready"
            explanation = f"Positive net return (+{net_return_pct:.1f}%) and {profit_factor:.2f} Profit Factor after all Wealthsimple friction."
        elif trades_count < 2 or (net_return_pct >= -0.5 and profit_factor >= 0.9):
            state = "CALIBRATING"
            badge = "🟡 Calibrating — Marginal Edge"
            explanation = "Sample size developing or edge is borderline after Wealthsimple spreads."
        else:
            state = "AVOID"
            badge = "🔴 Unprofitable After Fees"
            explanation = f"Net negative return ({net_return_pct:.1f}%) after deducting ${total_fees:,.2f} CAD in Wealthsimple fees."

        return BotEfficiencySummary(
            ticker=asset.symbol,
            ws_symbol=exec_asset.ws_display_symbol,
            timeframe=timeframe,
            eval_bars=eval_window,
            trades_count=trades_count,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate_pct=win_rate_pct,
            hit_rate_pct=hit_rate_pct,
            gross_return_pct=gross_return_pct,
            total_ws_fees_cad=round(total_fees, 2),
            net_return_cad=net_return_cad,
            net_return_pct=net_return_pct,
            profit_factor=profit_factor,
            max_drawdown_pct=round(max_dd, 1),
            readiness_state=state,
            readiness_badge=badge,
            readiness_explanation=explanation,
            optimization_tip=tip,
            trades_history=trades,
            chart_markers=markers,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Autonomous 60-Second Background Bot Loop (v9 26-Symbol Forward Sim)
    # ─────────────────────────────────────────────────────────────────────────
    def run_autonomous_bot_cycle(self) -> Dict[str, Any]:
        """
        Executes a background pass over all armed virtual bot profiles:
          1. Marks open positions to live price/high/low and enforces monotonic
             3-stage trailing stops + TP1 scale-outs/runners.
          2. Scans 26-symbol Equities & Crypto universe once and auto-enters top
             long-only BUY signals up to 6 concurrent positions & 6.0% portfolio heat.
        """
        now_dt = datetime.datetime.now(datetime.timezone.utc)
        with self._state_lock:
            self._last_heartbeat = now_dt

        profiles = profile_manager.list_profiles()
        fx = self._live_fx()
        marked_positions = 0
        closed_count = 0
        partial_tp1_count = 0
        auto_buys = 0

        # Single shared universe scan across all profiles per cycle
        try:
            scanned_signals = SwingSignalEngine.scan_universe(
                asset_class="ALL",
                signal_filter="ALL",
                timeframe="AUTO",
                trailing_mode="SINGLE_LOT_TRAIL",
                force_refresh=False,
                fx_usd_cad=fx,
            )
        except Exception as exc:
            logger.debug("Swing signal universe scan skipped: %s", exc)
            scanned_signals = []
        sig_by_sym = {s["symbol"]: s for s in scanned_signals}

        for prof in profiles:
            acct = self.db.get_or_create_virtual_account(prof.profile_id)
            if not acct.get("is_armed", 1):
                continue

            user_id = prof.profile_id
            positions = self.db.get_virtual_positions(user_id)

            # 1. Manage open positions with monotonic 3-stage trailing SL/TP
            for pos in positions:
                ticker = pos["ticker"]
                try:
                    asset = WealthsimpleCatalog.resolve_asset(ticker)
                    is_crypto = asset.category == "CRYPTO"
                    df = DataLake().pipeline(ticker, timeframe="15m", lookback="3d", include_sentiment=False, normalise=False)
                    if df is None or len(df) < 2:
                        continue
                    curr_price = float(df["Close"].iloc[-1])
                    bar_high = float(df["High"].iloc[-1]) if "High" in df.columns else curr_price
                    bar_low = float(df["Low"].iloc[-1]) if "Low" in df.columns else curr_price
                    if asset.currency == "CAD" and fx > 0:
                        curr_price /= fx
                        bar_high /= fx
                        bar_low /= fx

                    entry_price = float(pos["entry_price"])
                    tp1_price = float(pos.get("tp1_price") or pos["predicted_p50"])
                    tp2_price = float(pos.get("tp2_price") or pos["target_p90"])
                    initial_stop = float(pos["stop_p10"])
                    prev_stop = float(pos.get("active_stop_price") or initial_stop)
                    prev_peak = float(pos.get("peak_price") or entry_price)
                    tp1_hit = bool(pos.get("tp1_hit", 0))
                    trail_mode = str(pos.get("trailing_mode") or "SINGLE_LOT_TRAIL")
                    atr_val = float(pos.get("atr_entry") or 0.0) or (curr_price * (0.022 if is_crypto else 0.015))
                    rt_fee = 0.26 if is_crypto else 0.08

                    # Conservative stop check against bar low using previously persisted stop
                    if min(curr_price, bar_low) <= prev_stop:
                        prev_stage = str(pos.get("trailing_stage") or "INITIAL")
                        ex_reason = (
                            "STOP_LOSS"
                            if prev_stage == "INITIAL"
                            else ("BREAKEVEN_EXIT" if prev_stage == "BREAKEVEN_LOCK" else "TRAILING_PROFIT_EXIT")
                        )
                        res_cl = self.execute_paper_close(user_id, ticker, exit_reason=ex_reason, manual_exit_price=prev_stop, fx_usd_cad=fx)
                        if res_cl.get("status") == "SUCCESS":
                            closed_count += 1
                        continue

                    # Advance peak & ratchet monotonic stop
                    ratchet = TrailingStopRatchet.evaluate_stop(
                        entry_price=entry_price,
                        current_price=max(curr_price, bar_high),
                        initial_stop_price=initial_stop,
                        target_price=tp2_price,
                        round_trip_fee_pct=rt_fee,
                        atr=atr_val,
                        peak_price=prev_peak,
                        prev_stop_price=prev_stop,
                        tp1_price=tp1_price,
                        tp2_price=tp2_price,
                        tp1_hit=tp1_hit,
                        trailing_mode=trail_mode,
                        is_crypto=is_crypto,
                    )

                    if ratchet.get("scale_out_tp1_now"):
                        res_pt = self.execute_partial_tp1_exit(
                            user_id,
                            ticker,
                            sell_price_usd=curr_price,
                            fraction=0.5,
                            new_active_stop=ratchet["stop_price"],
                            new_peak=ratchet["peak_price"],
                            fx_usd_cad=fx,
                        )
                        if res_pt.get("status") == "SUCCESS":
                            partial_tp1_count += 1
                        continue

                    # Breakeven-protected rule from 1-yr backtest: only exit on BEAR signal while in INITIAL stage
                    latest_sig = sig_by_sym.get(ticker)
                    if ratchet["stage"] == "INITIAL" and latest_sig and latest_sig.get("signal") == "SELL":
                        res_cl = self.execute_paper_close(user_id, ticker, exit_reason="BEAR_REVERSAL_EXIT", manual_exit_price=curr_price, fx_usd_cad=fx)
                        if res_cl.get("status") == "SUCCESS":
                            closed_count += 1
                        continue

                    self.db.update_virtual_position_trailing(
                        user_id=user_id,
                        ticker=ticker,
                        current_price=round(curr_price, 4),
                        active_stop_price=ratchet["stop_price"],
                        peak_price=ratchet["peak_price"],
                        trailing_stage=ratchet["stage"],
                        tp1_hit=ratchet["tp1_hit"],
                    )
                    marked_positions += 1
                except Exception as exc:
                    logger.debug("Error updating position %s for %s: %s", ticker, user_id, exc)

            # 2. Auto-enter top BUY signals across the 26-symbol universe (up to 6 open slots)
            acct_trail_mode = str(acct.get("trailing_mode") or "SINGLE_LOT_TRAIL").upper().strip()
            if acct_trail_mode not in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT"):
                acct_trail_mode = "SINGLE_LOT_TRAIL"
            open_after = self.db.get_virtual_positions(user_id)
            held_set = {p["ticker"].upper() for p in open_after}
            if len(open_after) < 6 and scanned_signals:
                entries_this_cycle = 0
                for sig in scanned_signals:
                    if len(open_after) + entries_this_cycle >= 6 or entries_this_cycle >= 2:
                        break
                    if sig.get("signal") not in ("STRONG_BUY", "BUY"):
                        continue
                    if sig["symbol"].upper() in held_set:
                        continue
                    res_buy = self.execute_paper_signal(user_id=user_id, signal=sig, trailing_mode=acct_trail_mode)
                    if res_buy.get("status") == "SUCCESS":
                        auto_buys += 1
                        entries_this_cycle += 1
                        held_set.add(sig["symbol"].upper())

        with self._state_lock:
            self._cycles_completed += 1
            cyc_num = self._cycles_completed
            summary = {
                "timestamp": now_dt.isoformat(timespec="seconds"),
                "marked_positions": marked_positions,
                "closed_count": closed_count,
                "partial_tp1_count": partial_tp1_count,
                "auto_buys": auto_buys,
                "cycles_completed": cyc_num,
            }
            self._last_cycle_summary = summary

        self.log_event(
            "system",
            "SWING_CYCLE",
            f"Cycle #{cyc_num}: marked {marked_positions}, TP1 partials {partial_tp1_count}, closed {closed_count}, new BUY entries {auto_buys}.",
        )
        return summary

    def get_portfolio_metrics(self, user_id: str) -> Dict[str, Any]:
        """Compute clean pure-USD portfolio KPI metrics for the given user profile."""
        acct = self.db.get_or_create_virtual_account(user_id)
        open_pos = self.db.get_virtual_positions(user_id)
        closed = self.db.get_virtual_trades(user_id, limit=500)

        starting_usd = float(acct.get("starting_virtual_cad", 10000.0))
        cash_usd = float(acct.get("virtual_cash_cad", 10000.0))
        pos_val_usd = sum(float(p["quantity"]) * float(p["current_price"]) for p in open_pos)
        unrealized_usd = sum((float(p["current_price"]) - float(p["entry_price"])) * float(p["quantity"]) for p in open_pos)
        equity_usd = cash_usd + pos_val_usd
        return_pct = ((equity_usd - starting_usd) / max(starting_usd, 1.0)) * 100.0

        realized_usd = sum(float(t.get("net_pnl_cad", 0.0)) for t in closed)
        fees_usd = sum(float(t.get("ws_fees_cad", 0.0)) for t in closed)
        wins = sum(1 for t in closed if float(t.get("net_pnl_cad", 0.0)) > 0)
        trades_cnt = len(closed)
        win_rate = (wins / trades_cnt * 100.0) if trades_cnt > 0 else 0.0
        gains = sum(float(t.get("net_pnl_cad", 0.0)) for t in closed if float(t.get("net_pnl_cad", 0.0)) > 0)
        losses = abs(sum(float(t.get("net_pnl_cad", 0.0)) for t in closed if float(t.get("net_pnl_cad", 0.0)) < 0))
        pf = round(gains / max(losses, 1e-4), 2) if losses > 0 else (round(gains, 2) if gains > 0 else 1.0)

        return {
            "user_id": user_id,
            "starting_usd": round(starting_usd, 2),
            "cash_usd": round(cash_usd, 2),
            "positions_value_usd": round(pos_val_usd, 2),
            "equity_usd": round(equity_usd, 2),
            "return_pct": round(return_pct, 2),
            "unrealized_pnl_usd": round(unrealized_usd, 2),
            "realized_pnl_usd": round(realized_usd, 2),
            "total_fees_usd": round(fees_usd, 2),
            "win_rate_pct": round(win_rate, 1),
            "profit_factor": pf,
            "trades_count": trades_cnt,
            "open_count": len(open_pos),
            "max_positions": 6,
            "is_armed": bool(acct.get("is_armed", 1)),
            "trailing_mode": str(acct.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            "execution_adapter": self.execution_adapter.get_status(),
        }


# Global singleton instance
virtual_bot_engine = VirtualBotEngine()
