"""
TradeSense v9 — Long-Only Equities & Crypto Signal Engine
=========================================================
Produces institutional long-only BUY / SELL (Exit Long or Stay Cash) / WAIT
trade signals across the 26-symbol Wealthsimple-compatible equity & crypto basket:
  - Default Timeframes: 1D (5-15 trading days) for Equities, 4h (1-3 days) for Crypto
  - Automatic New-IPO Fallback (e.g. ANT): 1h bars when daily history < 45 bars
  - Causal Denoised 8-Model Quant Zoo + Regime Classifier confluence + OOS Skill gating
  - ATR-anchored Stop-Loss, TP1 (>= 1.6R), TP2 (>= 2.8R), Breakeven Lock (+1.0R)
  - Default Trailing Mode: SINGLE_LOT_TRAIL (100% Trailing TP, +21.57% in 1-yr backtest)
    with optional HYBRID_SCALE_OUT (50% TP1 scale-out + 50% Chandelier runner)
"""

from __future__ import annotations

import concurrent.futures
import datetime
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.data.data_feed import DataLake
from src.data.ws_catalog import WealthsimpleAsset, WealthsimpleCatalog, WealthsimpleFeeSchedule
from src.models.model_zoo import ModelZooEngine
from src.models.profit_engine import TOP_WEALTHSIMPLE_BASKET
from src.models.regime import MarketRegime, RegimeClassifier
from src.utils.logger import get_logger

logger = get_logger("hfp.signal_engine")


@dataclass
class TradeSignal:
    """Actionable long-only TradeSense v9 signal with SL, TP1/TP2, trailing & horizon."""

    symbol: str
    name: str
    asset_class: str  # "EQUITY" | "CRYPTO"
    category: str
    signal: str       # "STRONG_BUY" | "BUY" | "SELL" | "WAIT"
    spot_guidance: str  # "BUY_LONG" | "SELL_EXIT_LONG" | "SELL_BIAS_STAY_CASH" | "WAIT"
    timeframe: str
    horizon_label: str
    horizon_bars: int
    max_hold_bars: int
    is_ipo_fallback: bool
    entry_price: float
    entry_zone_low: float
    entry_zone_high: float
    stop_loss: float
    stop_loss_pct: float
    tp1_price: float
    tp1_pct: float
    tp2_price: float
    tp2_pct: float
    rr_tp1: float
    rr_tp2: float
    breakeven_trigger: float
    trailing_stop_enabled: bool
    trailing_profit_mode: str
    trailing_activation_price: float
    trailing_callback_pct: float
    atr_14: float
    atr_pct: float
    regime: str
    oos_skill_pct: float
    exp_return_pct: float
    net_ev_pct: float
    round_trip_fee_pct: float
    confidence_score: int
    earnings_warning: Optional[str] = None
    rationale_bullets: List[str] = field(default_factory=list)
    is_held: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "asset_class": self.asset_class,
            "category": self.category,
            "signal": self.signal,
            "spot_guidance": self.spot_guidance,
            "timeframe": self.timeframe,
            "horizon_label": self.horizon_label,
            "horizon_bars": self.horizon_bars,
            "max_hold_bars": self.max_hold_bars,
            "is_ipo_fallback": self.is_ipo_fallback,
            "entry_price": round(self.entry_price, 4),
            "entry_zone_low": round(self.entry_zone_low, 4),
            "entry_zone_high": round(self.entry_zone_high, 4),
            "stop_loss": round(self.stop_loss, 4),
            "stop_loss_pct": round(self.stop_loss_pct, 2),
            "tp1_price": round(self.tp1_price, 4),
            "tp1_pct": round(self.tp1_pct, 2),
            "tp2_price": round(self.tp2_price, 4),
            "tp2_pct": round(self.tp2_pct, 2),
            "rr_tp1": round(self.rr_tp1, 2),
            "rr_tp2": round(self.rr_tp2, 2),
            "breakeven_trigger": round(self.breakeven_trigger, 4),
            "trailing_stop_enabled": self.trailing_stop_enabled,
            "trailing_profit_mode": self.trailing_profit_mode,
            "trailing_activation_price": round(self.trailing_activation_price, 4),
            "trailing_callback_pct": round(self.trailing_callback_pct, 2),
            "atr_14": round(self.atr_14, 4),
            "atr_pct": round(self.atr_pct, 2),
            "regime": self.regime,
            "oos_skill_pct": round(self.oos_skill_pct, 2),
            "exp_return_pct": round(self.exp_return_pct, 2),
            "net_ev_pct": round(self.net_ev_pct, 2),
            "round_trip_fee_pct": round(self.round_trip_fee_pct, 2),
            "confidence_score": int(self.confidence_score),
            "earnings_warning": self.earnings_warning,
            "rationale_bullets": self.rationale_bullets,
            "is_held": self.is_held,
        }


class SwingSignalEngine:
    """Thread-safe 26-symbol Equities & Crypto signal scanner with TTL cache."""

    _lock = threading.Lock()
    _scan_cache: Dict[str, Tuple[float, List[TradeSignal]]] = {}
    _earnings_cache: Tuple[float, Set[str]] = (0.0, set())
    SCAN_TTL_SEC = 180

    @classmethod
    def _get_upcoming_earnings_tickers(cls) -> Set[str]:
        now = time.time()
        with cls._lock:
            if (now - cls._earnings_cache[0]) < 1800:
                return set(cls._earnings_cache[1])
        syms: Set[str] = set()
        try:
            from src.data.finnhub_client import finnhub_client
            if finnhub_client.is_configured():
                rows = finnhub_client.get_earnings_calendar(days_ahead=3) or []
                for r in rows:
                    sym = str(r.get("symbol") or "").upper().strip()
                    if sym:
                        syms.add(sym)
        except Exception:
            pass
        with cls._lock:
            cls._earnings_cache = (now, syms)
        return syms

    @staticmethod
    def _compute_atr_14(df: pd.DataFrame) -> float:
        closes = df["Close"].astype(float)
        highs = df["High"].astype(float) if "High" in df.columns else closes
        lows = df["Low"].astype(float) if "Low" in df.columns else closes
        tr = pd.concat([
            highs - lows,
            (highs - closes.shift(1)).abs(),
            (lows - closes.shift(1)).abs(),
        ], axis=1).max(axis=1)
        val = float(tr.rolling(14, min_periods=3).mean().iloc[-1])
        curr = float(closes.iloc[-1])
        if not np.isfinite(val) or val <= 0:
            return max(curr * 0.015, 1e-4)
        return val

    @staticmethod
    def _default_tf_params(asset: WealthsimpleAsset, req_tf: str) -> Tuple[str, str, int, int, str]:
        tf_req = (req_tf or "AUTO").lower().strip()
        is_crypto = asset.category == "CRYPTO"
        if tf_req == "auto":
            if is_crypto:
                return "4h", "90d", 10, 30, "1-3 days (4h Active Swing)"
            return "1d", "1y", 5, 20, "5-15 trading days (1D Swing)"
        if tf_req == "4h":
            return "4h", "90d", 10, 30, "1-3 days (4h Active Swing)"
        if tf_req == "1h":
            return "1h", "60d", 10, 25, "1.5-3 days (1h Swing)"
        if tf_req == "15m":
            return "15m", "15d", 8, 24, "4-8 hours (15m Intraday)"
        return "1d", "1y", 5, 20, "5-15 trading days (1D Swing)"

    @classmethod
    def generate_signal(
        cls,
        symbol: str,
        timeframe: str = "AUTO",
        trailing_mode: str = "SINGLE_LOT_TRAIL",
        held_tickers: Optional[Set[str]] = None,
        ws_tier: str = "Core",
        usd_account_active: bool = False,
        fx_usd_cad: float = 1.39,
        df_override: Optional[pd.DataFrame] = None,
    ) -> Optional[TradeSignal]:
        """Generate a normalized USD long-only TradeSignal for an equity or crypto ticker."""
        try:
            asset, exec_asset, _ = WealthsimpleCatalog.get_execution_route(symbol, use_proxy=False)
            is_crypto = asset.category == "CRYPTO"
            asset_class = "CRYPTO" if is_crypto else "EQUITY"
            held_set = {t.upper().strip() for t in (held_tickers or set())}
            is_held = (asset.symbol.upper() in held_set) or (exec_asset.symbol.upper() in held_set)

            tf, lookback, horizon_bars, max_hold_bars, horizon_label = cls._default_tf_params(asset, timeframe)
            is_ipo_fallback = False

            lake = DataLake()
            if df_override is not None:
                df = df_override.copy()
            else:
                df = lake.fetch(asset.symbol, timeframe=tf, lookback=lookback)
                # Automatic New-IPO fallback (e.g. ANT listed Nov 2026 with <45 daily sessions)
                if not is_crypto and tf == "1d" and (df is None or len(df) < 45):
                    df_1h = lake.fetch(asset.symbol, timeframe="1h", lookback="60d")
                    if df_1h is not None and len(df_1h) >= 20:
                        df = df_1h
                        tf = "1h"
                        horizon_bars = 5
                        max_hold_bars = 20
                        horizon_label = "IPO 1h Swing (1-3 days)"
                        is_ipo_fallback = True

            if df is None or len(df) < 15:
                return None

            # Normalize .TO CAD equity OHLC strictly to USD
            if asset.currency == "CAD" and fx_usd_cad > 0:
                df = df.copy()
                for col in ("Open", "High", "Low", "Close"):
                    if col in df.columns:
                        df[col] = df[col].astype(float) / float(fx_usd_cad)

            curr_price = float(df["Close"].iloc[-1])
            if curr_price <= 0:
                return None

            reg = RegimeClassifier().classify(df)
            atr_14 = cls._compute_atr_14(df)
            atr_pct = (atr_14 / curr_price) * 100.0

            # Quant Zoo evaluation (if >= 35 bars; new IPO < 35 uses technical momentum prior)
            oos_skill = 0.0
            exp_ret_pct = 0.0
            p10_price = curr_price * (1.0 - 0.025)
            p50_price = curr_price * (1.0 + 0.015)
            p90_price = curr_price * (1.0 + 0.045)

            if len(df) >= 35:
                zoo_res = ModelZooEngine.train_and_evaluate(
                    df=df,
                    asset=asset,
                    horizon_bars=horizon_bars,
                    force_retrain=False,
                )
                p10_price = float(zoo_res.get("consensus_p10", p10_price))
                p50_price = float(zoo_res.get("consensus_p50", p50_price))
                p90_price = float(zoo_res.get("consensus_p90", p90_price))
                exp_ret_pct = float(zoo_res.get("exp_return_pct", 0.0))
                oos_skill = float(zoo_res.get("denoising_audit", {}).get("ensemble_oos_skill_pct", 0.0))
            else:
                # Young IPO technical momentum prior until >= 35 hourly bars accumulate
                oos_skill = 1.0 if reg.regime == MarketRegime.BULL_TREND else 0.0
                exp_ret_pct = max(0.0, reg.ema_spread_pct * 0.8) if reg.regime == MarketRegime.BULL_TREND else min(0.0, reg.ema_spread_pct)
                p50_price = curr_price * (1.0 + exp_ret_pct / 100.0)

            # Fee math (crypto direct spot exchange friction ~0.26% vs WS equity 0.08%)
            fee_info = WealthsimpleFeeSchedule.calculate_fee(asset, 500.0, ws_tier, usd_account_active)
            rt_fee_pct = 0.26 if is_crypto else float(fee_info.round_trip_total_pct)

            # Stop-Loss & TP1 / TP2 geometry
            if is_crypto:
                sl_mult, sl_min, sl_max = 1.8, 0.025, 0.075
                callback_pct = 2.75
            else:
                sl_mult, sl_min, sl_max = 1.5, 0.015, 0.050
                callback_pct = 1.50

            atr_sl_frac = min(max(sl_mult * (atr_pct / 100.0), sl_min), sl_max)
            conformal_down = abs(curr_price - p10_price) / curr_price if p10_price < curr_price else atr_sl_frac
            sl_frac = min(max(0.65 * atr_sl_frac + 0.35 * conformal_down, sl_min), sl_max)
            stop_loss = curr_price * (1.0 - sl_frac)
            risk_dist = max(curr_price - stop_loss, curr_price * 0.005)

            tp1_price = curr_price + max(1.6 * risk_dist, p50_price - curr_price)
            tp2_price = curr_price + max(2.8 * risk_dist, p90_price - curr_price, (tp1_price - curr_price) * 1.65)

            tp1_frac = (tp1_price - curr_price) / curr_price
            tp2_frac = (tp2_price - curr_price) / curr_price
            rr_tp1 = tp1_frac / max(sl_frac, 1e-5)
            rr_tp2 = tp2_frac / max(sl_frac, 1e-5)
            be_trigger = curr_price + risk_dist
            net_ev_pct = exp_ret_pct - rt_fee_pct

            # Earnings blackout check
            earn_syms = cls._get_upcoming_earnings_tickers() if not is_crypto else set()
            earn_warn = f"Upcoming earnings within 3d for {asset.symbol}" if asset.symbol.upper() in earn_syms else None

            # Strict Long-Only Decision Matrix
            reasons: List[str] = [
                f"Regime: {reg.regime.value} (ADX {reg.adx:.1f}, RSI {reg.rsi:.1f}, BB %B {reg.bb_pct_b:.2f})",
                f"Quant Zoo OOS Skill: {oos_skill:+.1f}% vs Random Walk · Forecast {exp_ret_pct:+.2f}%",
                f"Trailing SL: 3-stage ratchet (${stop_loss:,.2f} -> Breakeven @ ${be_trigger:,.2f} -> Trail past TP1 ${tp1_price:,.2f})",
            ]
            if is_ipo_fallback:
                reasons.append(f"New IPO {tf.upper()} fallback active — size capped conservatively.")
            if earn_warn:
                reasons.append(f"Gap Risk Guard: {earn_warn}")

            trailing_norm = (trailing_mode or "SINGLE_LOT_TRAIL").upper().strip()
            if trailing_norm not in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT"):
                trailing_norm = "SINGLE_LOT_TRAIL"

            overbought_exhaustion = (reg.rsi > 74.0) and (reg.bb_pct_b > 0.94)
            bearish_model_call = (oos_skill > 0.0) and (exp_ret_pct <= -max(0.60, 2.0 * rt_fee_pct))
            favorable_long_regime = (
                (reg.regime == MarketRegime.BULL_TREND and reg.bb_pct_b <= 0.90)
                or (reg.regime == MarketRegime.RANGING_CHOP and reg.bb_pct_b <= 0.24 and reg.rsi < 40.0)
            )
            min_ev_hurdle = max(0.50, 2.0 * rt_fee_pct)

            if reg.regime == MarketRegime.BEAR_TREND or overbought_exhaustion or bearish_model_call:
                signal = "SELL"
                spot_guidance = "SELL_EXIT_LONG" if is_held else "SELL_BIAS_STAY_CASH"
                conf = int(np.clip(55 + abs(exp_ret_pct) * 5 + (10 if reg.regime == MarketRegime.BEAR_TREND else 0), 50, 94))
                reasons.append("Action: Close long if held; stay in cash (long-only — zero shorting).")
            elif earn_warn:
                signal = "WAIT"
                spot_guidance = "WAIT"
                conf = 45
                reasons.append("Held in WAIT due to earnings gap blackout.")
            elif not favorable_long_regime:
                signal = "WAIT"
                spot_guidance = "WAIT"
                conf = 48
                reasons.append("Ranging chop without oversold setup — avoiding fee churn.")
            elif oos_skill <= 0.0:
                signal = "WAIT"
                spot_guidance = "WAIT"
                conf = 40
                reasons.append("Suppressed by OOS Skill Gate (<= 0% edge vs Random Walk).")
            elif exp_ret_pct < min_ev_hurdle or net_ev_pct <= 0.15 or rr_tp1 < 1.55:
                signal = "WAIT"
                spot_guidance = "WAIT"
                conf = 50
                reasons.append(f"Expected move ({exp_ret_pct:+.2f}%) or R:R ({rr_tp1:.2f}x) below hurdle.")
            else:
                signal = "STRONG_BUY" if (exp_ret_pct >= 1.5 and reg.regime == MarketRegime.BULL_TREND and oos_skill >= 1.0) else "BUY"
                spot_guidance = "BUY_LONG"
                conf = int(np.clip(62 + exp_ret_pct * 4 + max(0.0, oos_skill) * 1.5, 60, 96))
                reasons.append(f"Action: Enter Long near ${curr_price:,.2f} (R:R {rr_tp1:.2f}:1 TP1 / {rr_tp2:.2f}:1 TP2).")

            entry_zone_low = curr_price * (1.0 - min(0.004, atr_pct / 400.0))
            entry_zone_high = curr_price * (1.0 + min(0.004, atr_pct / 400.0))

            return TradeSignal(
                symbol=asset.symbol,
                name=asset.name,
                asset_class=asset_class,
                category=asset.category,
                signal=signal,
                spot_guidance=spot_guidance,
                timeframe=tf.upper() if tf == "1d" else tf,
                horizon_label=horizon_label,
                horizon_bars=horizon_bars,
                max_hold_bars=max_hold_bars,
                is_ipo_fallback=is_ipo_fallback,
                entry_price=curr_price,
                entry_zone_low=entry_zone_low,
                entry_zone_high=entry_zone_high,
                stop_loss=stop_loss,
                stop_loss_pct=sl_frac * 100.0,
                tp1_price=tp1_price,
                tp1_pct=tp1_frac * 100.0,
                tp2_price=tp2_price,
                tp2_pct=tp2_frac * 100.0,
                rr_tp1=rr_tp1,
                rr_tp2=rr_tp2,
                breakeven_trigger=be_trigger,
                trailing_stop_enabled=True,
                trailing_profit_mode=trailing_norm,
                trailing_activation_price=tp1_price,
                trailing_callback_pct=callback_pct,
                atr_14=atr_14,
                atr_pct=atr_pct,
                regime=reg.regime.value,
                oos_skill_pct=oos_skill,
                exp_return_pct=exp_ret_pct,
                net_ev_pct=net_ev_pct,
                round_trip_fee_pct=rt_fee_pct,
                confidence_score=conf,
                earnings_warning=earn_warn,
                rationale_bullets=reasons,
                is_held=is_held,
            )
        except Exception as exc:
            logger.debug("Signal generation skipped for %s: %s", symbol, exc)
            return None

    @classmethod
    def scan_universe(
        cls,
        asset_class: str = "ALL",
        signal_filter: str = "ALL",
        timeframe: str = "AUTO",
        trailing_mode: str = "SINGLE_LOT_TRAIL",
        held_tickers: Optional[Set[str]] = None,
        force_refresh: bool = False,
        fx_usd_cad: float = 1.39,
    ) -> List[Dict[str, Any]]:
        """Parallel scan across all 26 equities & crypto with 180s cache."""
        tf_key = (timeframe or "AUTO").upper().strip()
        mode_key = (trailing_mode or "SINGLE_LOT_TRAIL").upper().strip()
        cache_key = f"{tf_key}:{mode_key}"
        now = time.time()

        raw_signals: Optional[List[TradeSignal]] = None
        if not force_refresh:
            with cls._lock:
                hit = cls._scan_cache.get(cache_key)
                if hit and (now - hit[0]) < cls.SCAN_TTL_SEC:
                    raw_signals = hit[1]

        if raw_signals is None:
            computed: List[TradeSignal] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futs = {
                    pool.submit(
                        cls.generate_signal,
                        sym,
                        timeframe=timeframe,
                        trailing_mode=mode_key,
                        held_tickers=None,
                        fx_usd_cad=fx_usd_cad,
                    ): sym
                    for sym in TOP_WEALTHSIMPLE_BASKET
                }
                for fut in concurrent.futures.as_completed(futs):
                    sig = fut.result()
                    if sig is not None:
                        computed.append(sig)
            with cls._lock:
                cls._scan_cache[cache_key] = (time.time(), computed)
            raw_signals = computed

        ac_f = (asset_class or "ALL").upper().strip()
        sig_f = (signal_filter or "ALL").upper().strip()
        held_set = {t.upper().strip() for t in (held_tickers or set())}
        rank_order = {"STRONG_BUY": 0, "BUY": 1, "SELL": 2, "WAIT": 3}

        out: List[Dict[str, Any]] = []
        for s in raw_signals:
            if ac_f != "ALL" and s.asset_class != ac_f:
                continue
            d = s.to_dict()
            is_h = s.symbol.upper() in held_set
            d["is_held"] = is_h
            if s.signal == "SELL":
                d["spot_guidance"] = "SELL_EXIT_LONG" if is_h else "SELL_BIAS_STAY_CASH"
            if sig_f == "BUY" and s.signal not in ("BUY", "STRONG_BUY"):
                continue
            if sig_f in ("SELL", "WAIT") and s.signal != sig_f:
                continue
            out.append(d)

        out.sort(key=lambda r: (rank_order.get(r["signal"], 9), -r["net_ev_pct"], -r["confidence_score"]))
        return out
