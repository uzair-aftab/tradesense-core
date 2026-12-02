# TradeSense v10.0 — Long-Only Equities & Crypto Signals + Forward Paper Simulation

> Focused financial signals and paper trading platform across **26 US/TSX Equities and Cryptocurrencies (USD)** — delivering strict **long-only `BUY` / `SELL` / `WAIT` signals**, **3-stage monotonic trailing stop-losses**, **`TP1` / `TP2` profit brackets**, **1-year zero-lookahead walk-forward validation (`+21.57%`)**, and an **autonomous 60-second forward paper trading simulator (`$10,000 USD`)**.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![TradingView](https://img.shields.io/badge/TradingView-Lightweight%20Charts%20v4-131722.svg)](https://www.tradingview.com/HTML5-stock-forex-bitcoin-charting-library/)

---

## Core Mission & Verified Strategy Rules

1. **Strict Long-Only (Zero Short Selling)**:
   - `STRONG_BUY` / `BUY`: Enter long at limit price with ATR/conformal bracket.
   - `SELL`: Exit open long position or **stay in cash** (Bear-Trend Cash Lock).
   - `WAIT`: Regime chop or sub-hurdle edge — stay sidelined to avoid fee churn.
2. **26-Symbol Equities & Crypto Watchlist**:
   - **Equities (`1D`, 5–15 trading days; new IPOs auto-`1h`)**: `SPY`, `QQQ`, `IBIT`, `NVDA`, `AAPL`, `MSFT`, `AMZN`, `GOOGL`, `META`, `AVGO`, `MU`, `MRVL`, `NBIS`, `SPCX`, `ANT`, `TSLA`, `AMD`, `PLTR`, `COIN`, `SHOP.TO`, `RY.TO`, `CLS.TO`, `VFV.TO`.
   - **Crypto (`4h`, 1–3 days)**: `BTC-USD`, `ETH-USD`, `SOL-USD`.
3. **3-Stage Monotonic Trailing Risk & Profit Taking**:
   - **Stage 1 (`INITIAL`)**: Hard ATR + Split Conformal stop-loss (`1.5× ATR` Equities / `1.8× ATR` Crypto).
   - **Stage 2 (`BREAKEVEN_LOCK` at `+1.0R`)**: Raises stop to `entry + round-trip fees + 0.10%` buffer (strictly monotonic upward).
   - **Stage 3 (`TRAILING_PROFIT` past `TP1 >= 1.6R` & `TP2 >= 2.8R`)**:
     - **`SINGLE_LOT_TRAIL` (Default `100% Trailing TP`)**: +21.57% in 1-yr walk-forward backtest (Sharpe `1.22`, MaxDD `-9.71%`, Profit Factor `1.47` vs `SPY +9.81%`).
     - **`HYBRID_SCALE_OUT` (Optional Toggle)**: Takes 50% profit at `TP1` and trails the 50% runner behind Chandelier peaks.
4. **Forward Paper Simulation (`$10,000 USD` per profile)**:
   - Marks all open positions every 60s and auto-enters top `BUY` signals up to 6 concurrent positions (`1.5%` risk per trade, `6.0%` portfolio heat cap).
   - Clean `ExecutionAdapter` seam ready for regulated Canadian/Ontario broker APIs (`IBKR Canada` for equities, `Kraken / NDAX` for crypto).

---

## Permanent Gateway URL

```
https://uzair-aftab.github.io/tradesense-gateway/
```

---

## Quickstart & Testing

```powershell
# Run local FastAPI server on http://127.0.0.1:8010
python run.py

# Run server + Cloudflare tunnel synced to gateway
python start_public_server.py

# Run verification test suite
pytest tests/ -v
```

---

## Repository Structure

```
Trading/
├── src/
│   ├── data/
│   │   ├── data_feed.py              # OHLCV ingestion (1D / causal 4h / 1h / 15m) & live USD/CAD FX
│   │   ├── database.py               # SQLite WAL persistence (profiles, virtual accounts, trailing positions, ledger)
│   │   ├── profiles.py               # Passwordless multi-profile switcher (Uzair, Waleed)
│   │   ├── ws_catalog.py             # Curated 26-symbol Equities & Crypto metadata
│   │   └── backtest_1yr_baseline.json# Verified 1-year walk-forward benchmark (26 symbols)
│   ├── models/
│   │   ├── model_zoo.py              # Causal MAD+Kalman denoiser + 8-model ensemble & Split Conformal CQR
│   │   ├── regime.py                 # BULL_TREND / RANGING_CHOP / BEAR_TREND Cash Lock classifier
│   │   ├── profit_engine.py          # MarketHoursGuard, PositionRiskSizer, Monotonic TrailingStopRatchet
│   │   ├── signal_engine.py          # 26-symbol long-only SwingSignalEngine (1D equities, 4h crypto, 1h IPO fallback)
│   │   ├── execution_adapter.py      # PaperExecutionAdapter + IBKR/Kraken automation seam
│   │   └── virtual_bot.py            # Pure-USD autonomous 60s forward paper simulation engine
│   └── web/
│       ├── server.py                 # Streamlined v10 FastAPI backend
│       ├── templates/                # Clean Slate-950 login.html & index.html (3 tabs)
│       └── static/js/app.js          # v10 frontend controller
├── tests/                            # Core verification tests
└── archive/v8_legacy/                # Safely archived legacy WS Predict, FinBERT, QuantLab & scanner modules
```
