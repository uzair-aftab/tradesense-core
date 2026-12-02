"""
Archived TradeSense v7/v8 Multi-Pair Net-EV Opportunity Scanner (AlphaScanner)
==============================================================================
Snapshot from src/models/profit_engine.py prior to v10.0 cleanup.
Replaced in active use by SwingSignalEngine (src/models/signal_engine.py)
and its 26-symbol long-only signal pipeline.
"""

from __future__ import annotations

import concurrent.futures
import datetime
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.data.data_feed import DataLake
from src.data.ws_catalog import WealthsimpleCatalog, WealthsimpleFeeSchedule
from src.models.profit_engine import TOP_WEALTHSIMPLE_BASKET
from src.models.regime import MarketRegime, RegimeClassifier
from src.utils.logger import get_logger

logger = get_logger("hfp.legacy_alpha_scanner")


@dataclass
class AlphaOpportunity:
    symbol: str
    name: str
    category: str
    optimal_route_symbol: str
    current_price: float
    target_price: float
    p10_stop: float
    upside_pct: float
    downside_pct: float
    round_trip_fee_pct: float
    net_ev_pct: float
    hit_rate_pct: float
    regime: str
    action: str  # "STRONG_BUY", "TACTICAL_BUY", "HOLD_WAIT", "AVOID_FEES"
    earnings_warning: Optional[str]
    tfsa_status: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "category": self.category,
            "optimal_route_symbol": self.optimal_route_symbol,
            "current_price": self.current_price,
            "target_price": self.target_price,
            "p10_stop": self.p10_stop,
            "upside_pct": self.upside_pct,
            "downside_pct": self.downside_pct,
            "round_trip_fee_pct": self.round_trip_fee_pct,
            "net_ev_pct": self.net_ev_pct,
            "hit_rate_pct": self.hit_rate_pct,
            "regime": self.regime,
            "action": self.action,
            "earnings_warning": self.earnings_warning,
            "tfsa_status": self.tfsa_status,
        }


class AlphaScanner:
    """Scans liquid Wealthsimple universe and ranks opportunities by Net Expected Value %."""

    _cached_scan: Optional[List[AlphaOpportunity]] = None
    _cached_timestamp: Optional[datetime.datetime] = None

    @classmethod
    def _evaluate_single_asset(
        cls,
        sym: str,
        ws_tier: str = "Core",
        usd_account_active: bool = False,
    ) -> Optional[AlphaOpportunity]:
        """Evaluates a single asset using live data and optimal fee route."""
        try:
            primary_asset, exec_asset, is_proxied = WealthsimpleCatalog.get_execution_route(sym, use_proxy=True)
            df = DataLake().pipeline(sym, timeframe="1h", lookback="30d", include_sentiment=False, normalise=False)
            if df is None or len(df) < 25:
                return None

            curr_price = float(df["Close"].iloc[-1])
            regime_ctx = RegimeClassifier().classify(df)
            regime_name = regime_ctx.regime.value

            fee_info = WealthsimpleFeeSchedule.calculate_fee(exec_asset, 500.0, ws_tier, usd_account_active)
            rt_fee_pct = fee_info.round_trip_total_pct

            closes = df["Close"].astype(float)
            ema9 = closes.ewm(span=9).mean().iloc[-1]
            ema21 = closes.ewm(span=21).mean().iloc[-1]
            vol_20 = float(closes.pct_change().tail(20).std() * np.sqrt(5)) * 100.0
            drift_pct = float(np.clip(((curr_price - ema21) / curr_price) * 100.0 * 0.5, -4.0, 4.0))

            if regime_ctx.regime == MarketRegime.BULL_TREND:
                upside_pct = max(1.2, vol_20 * 1.1 + drift_pct)
                downside_pct = max(0.8, vol_20 * 0.65)
                hit_rate = 65.0
            elif regime_ctx.regime == MarketRegime.BEAR_TREND:
                upside_pct = max(0.4, vol_20 * 0.5)
                downside_pct = max(1.5, vol_20 * 1.2)
                hit_rate = 36.0
            else:
                upside_pct = max(0.8, vol_20 * 0.8)
                downside_pct = max(0.8, vol_20 * 0.8)
                hit_rate = 52.0

            p_hit = hit_rate / 100.0
            net_ev_pct = round((p_hit * upside_pct - (1.0 - p_hit) * downside_pct) - rt_fee_pct, 2)

            p90_t = curr_price * (1.0 + upside_pct / 100.0)
            p10_s = curr_price * (1.0 - downside_pct / 100.0)

            if net_ev_pct >= 1.0 and regime_ctx.regime == MarketRegime.BULL_TREND:
                action = "STRONG_BUY"
            elif net_ev_pct >= 0.2:
                action = "TACTICAL_BUY"
            elif net_ev_pct >= -0.5:
                action = "HOLD_WAIT"
            else:
                action = "AVOID_FEES"

            tfsa = "TFSA Eligible (0% Tax)" if primary_asset.category != "CRYPTO" else (
                f"Tax-Free via {exec_asset.symbol}" if is_proxied else "Taxable (Consider Proxy)"
            )

            return AlphaOpportunity(
                symbol=sym,
                name=primary_asset.name,
                category=primary_asset.category,
                optimal_route_symbol=exec_asset.symbol,
                current_price=round(curr_price, 2),
                target_price=round(p90_t, 2),
                p10_stop=round(p10_s, 2),
                upside_pct=round(upside_pct, 2),
                downside_pct=round(downside_pct, 2),
                round_trip_fee_pct=round(rt_fee_pct, 2),
                net_ev_pct=net_ev_pct,
                hit_rate_pct=hit_rate,
                regime=regime_name,
                action=action,
                earnings_warning=None,
                tfsa_status=tfsa,
            )
        except Exception as exc:
            logger.debug("Error scanning %s: %s", sym, exc)
            return None

    @classmethod
    def scan_opportunities(
        cls,
        basket: Optional[List[str]] = None,
        force_refresh: bool = False,
        ws_tier: str = "Core",
        usd_account_active: bool = False,
    ) -> List[AlphaOpportunity]:
        """Scans the basket in parallel and returns Net-EV ranked opportunities."""
        now = datetime.datetime.now()
        if (
            not force_refresh
            and cls._cached_scan is not None
            and cls._cached_timestamp is not None
            and (now - cls._cached_timestamp).total_seconds() < 180
        ):
            return cls._cached_scan

        tickers = basket or TOP_WEALTHSIMPLE_BASKET
        opportunities: List[AlphaOpportunity] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(cls._evaluate_single_asset, sym, ws_tier, usd_account_active): sym
                for sym in tickers
            }
            for fut in concurrent.futures.as_completed(futures):
                opp = fut.result()
                if opp is not None:
                    opportunities.append(opp)

        opportunities.sort(key=lambda x: x.net_ev_pct, reverse=True)
        cls._cached_scan = opportunities
        cls._cached_timestamp = now
        return opportunities
