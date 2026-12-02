# Archived Legacy Modules (`v7` / `v8` / `v9` Pre-Cleanup)

These modules, frontend views, and tests were archived on `2026-12-01` during the **TradeSense v10.0** cleanup so the active application focuses exclusively on:
1. **26-Symbol Long-Only Equities & Crypto Signals** (including `NBIS`, `SPCX`, `ANT`, `AMZN`, `MU`, `META`, `AVGO`, `GOOGL`, `MRVL`).
2. **Explicit Risk & Profit Brackets (USD)** with **3-Stage Monotonic Trailing Stop-Loss** and **100% Trailing Take-Profit** (`SINGLE_LOT_TRAIL` default + `HYBRID_SCALE_OUT` toggle).
3. **Active Forward Paper Trading Simulation** (`$10,000 USD` per profile) + **1-Year Walk-Forward Backtest Proof**.

## Inventory

### Moved Standalone Modules (`git mv` — full history preserved)
- `src/data/prediction_feed.py` — Kalshi v2 & Wealthsimple Predict prediction market feed
- `src/data/finbert_engine.py` — GPU `ProsusAI/finbert` sentiment scorer for event contracts & news wire
- `src/data/market_intel.py` — Multi-source news wire & macro topic intelligence engine
- `src/models/prediction_engine.py` — Event contract fair-probability & Kelly sizing engine
- `src/models/prediction_bot.py` — Prediction market paper bot & Brier audit engine
- `src/models/adaptive_predictor.py` — Unused legacy adaptive predictor
- `src/web/static/js/predictions.js` — WS Predict UI controller
- `tests/test_predictions_v8.py` — WS Predict v8 test suite

### Snapshots Copied Before v10 Refactor
- `snapshots/server_v9.py` — Pre-v10 FastAPI server (`src/web/server.py`) with WS Predict, Quant Lab, AlphaScanner & real WS copier endpoints
- `snapshots/index_v9.html` — Pre-v10 4-tab terminal HTML
- `snapshots/app_v9.js` — Pre-v10 terminal JS controller
- `snapshots/login_v9.html` — Pre-v10 WS Predict login page
- `snapshots/legacy_alpha_scanner.py` — Extracted `AlphaOpportunity` & `AlphaScanner` from `src/models/profit_engine.py`

## Database Preservation Note
All existing tables in `data/tradesense.db` (including legacy `prediction_paper_*`, `real_ws_*`, `wealthsimple_trades`, and user history) remain completely intact inside SQLite with zero data loss; the active v10 server simply stops loading or serving those legacy subsystems.
