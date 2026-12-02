"""
TradeSense v10 — Broker Execution Adapter Seam
==============================================
Provides a clean boundary between signal generation / risk sizing and order execution:
  - PaperExecutionAdapter (Active Default): executes long-only signals inside VirtualBotEngine
  - Future Toronto/Ontario Regulated API Targets (documented in BrokerReadinessNote):
      * Interactive Brokers Canada (IBKR Client Portal / TWS API) for US/TSX Equities
      * Kraken / NDAX API for Spot Crypto in Ontario
    (Wealthsimple has no public automated trading API.)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ExecutionOrderResult:
    """Standardized execution response across paper and future live adapters."""

    status: str  # "SUCCESS" | "ERROR"
    broker_name: str
    mode: str    # "PAPER" | "LIVE"
    message: str
    symbol: str
    side: str    # "BUY" | "SELL_EXIT_LONG"
    fill_price_usd: float = 0.0
    quantity: float = 0.0
    alloc_usd: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "broker_name": self.broker_name,
            "mode": self.mode,
            "message": self.message,
            "symbol": self.symbol,
            "side": self.side,
            "fill_price_usd": self.fill_price_usd,
            "quantity": self.quantity,
            "alloc_usd": self.alloc_usd,
        }


BrokerReadinessNote: Dict[str, Any] = {
    "active_adapter": "PaperExecutionAdapter ($10,000 USD Simulation)",
    "short_selling": "DISABLED (Strict Long-Only)",
    "jurisdiction": "Toronto, Ontario, Canada",
    "regulated_targets": [
        {
            "broker": "Interactive Brokers Canada (IBKR)",
            "asset_classes": "US & TSX Equities / ETFs",
            "api": "TWS API / Client Portal REST",
            "status": "READY_FOR_ADAPTER",
        },
        {
            "broker": "Kraken / NDAX",
            "asset_classes": "Spot Crypto (BTC, ETH, SOL)",
            "api": "Authenticated REST + WebSocket",
            "status": "READY_FOR_ADAPTER",
        },
    ],
    "wealthsimple_note": "Wealthsimple does not offer a public retail trading API.",
}


class ExecutionAdapter(ABC):
    """Abstract execution interface for long-only swing order routing."""

    broker_name: str = "AbstractAdapter"
    mode: str = "PAPER"
    is_live: bool = False

    @abstractmethod
    def place_long_buy(
        self,
        user_id: str,
        signal: Dict[str, Any],
        capital_usd: Optional[float] = None,
        trailing_mode: Optional[str] = None,
    ) -> ExecutionOrderResult:
        """Submit a long-only BUY order anchored by signal SL/TP/trailing levels."""

    @abstractmethod
    def close_long_position(
        self,
        user_id: str,
        ticker: str,
        exit_reason: str = "MANUAL_CLOSE",
    ) -> ExecutionOrderResult:
        """Close an existing long position (never opens a short)."""

    @classmethod
    def get_status(cls) -> Dict[str, Any]:
        return {
            "broker_name": cls.broker_name,
            "mode": cls.mode,
            "is_live": cls.is_live,
            "readiness": BrokerReadinessNote,
        }


class PaperExecutionAdapter(ExecutionAdapter):
    """Active simulation adapter backed by VirtualBotEngine SQLite ledger."""

    broker_name = "PaperExecutionAdapter"
    mode = "PAPER"
    is_live = False

    def __init__(self, bot_engine: Any):
        self._bot = bot_engine

    def place_long_buy(
        self,
        user_id: str,
        signal: Dict[str, Any],
        capital_usd: Optional[float] = None,
        trailing_mode: Optional[str] = None,
    ) -> ExecutionOrderResult:
        res = self._bot.execute_paper_signal(
            user_id=user_id,
            signal=signal,
            capital_usd=capital_usd,
            trailing_mode=trailing_mode,
        )
        return ExecutionOrderResult(
            status=str(res.get("status", "ERROR")),
            broker_name=self.broker_name,
            mode=self.mode,
            message=str(res.get("message", "")),
            symbol=str(signal.get("symbol", "")),
            side="BUY",
            fill_price_usd=float(res.get("entry_price", 0.0) or 0.0),
            alloc_usd=float(res.get("alloc_usd", 0.0) or 0.0),
            raw=res,
        )

    def close_long_position(
        self,
        user_id: str,
        ticker: str,
        exit_reason: str = "MANUAL_CLOSE",
    ) -> ExecutionOrderResult:
        res = self._bot.execute_paper_close(
            user_id=user_id,
            ticker=ticker,
            exit_reason=exit_reason,
        )
        return ExecutionOrderResult(
            status=str(res.get("status", "ERROR")),
            broker_name=self.broker_name,
            mode=self.mode,
            message=str(res.get("message", "")),
            symbol=ticker,
            side="SELL_EXIT_LONG",
            fill_price_usd=float(res.get("exit_price", 0.0) or 0.0),
            raw=res,
        )
