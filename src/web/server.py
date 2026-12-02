"""
TradeSense v10.0 — Clean-Slate Equities & Crypto Signals + Forward Paper Simulation
====================================================================================
Streamlined institutional FastAPI server focused exclusively on:
  1. 26-Symbol Long-Only Equities & Crypto BUY/SELL/WAIT Signals (USD)
  2. Explicit Entry, 3-Stage Monotonic Trailing SL, BE (+1R), TP1/TP2 & Horizons
  3. Active 60s Forward Paper Trading Simulation ($10,000 USD per profile)
  4. Verified 1-Year Zero-Lookahead Backtest Baseline Proof
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.data.data_feed import DataLake, get_usd_cad_fx
from src.data.database import db_manager
from src.data.profiles import UserProfile, profile_manager
from src.data.ws_catalog import WealthsimpleCatalog
from src.models.profit_engine import MarketHoursGuard, TrailingStopRatchet
from src.models.signal_engine import SwingSignalEngine
from src.models.virtual_bot import virtual_bot_engine
from src.utils.logger import get_logger
from src.web.auth_cookie import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    get_authenticated_profile,
)

logger = get_logger("hfp.web")

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
BACKTEST_BASELINE_PATH = BASE_DIR.parent / "data" / "backtest_1yr_baseline.json"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Background Forward Paper Simulation Loop (Every 60s)
# ─────────────────────────────────────────────────────────────────────────────
async def _autonomous_bot_task():
    """Marks trailing stops and executes long-only paper simulation cycles every 60s."""
    logger.info("TradeSense v10 forward paper simulation loop started (60s cycle).")
    while True:
        try:
            await asyncio.sleep(60)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, virtual_bot_engine.run_autonomous_bot_cycle)
        except asyncio.CancelledError:
            logger.info("TradeSense v10 forward paper simulation loop stopped.")
            break
        except Exception as exc:
            logger.warning("Autonomous simulation loop warning: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_manager.init_db()
    profile_manager.ensure_default_profiles()
    bot_task = asyncio.create_task(_autonomous_bot_task())
    yield
    bot_task.cancel()
    try:
        await bot_task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="TradeSense",
    version="10.0.0",
    description="Long-Only Equities & Crypto Signals, Monotonic Trailing Risk & Forward Paper Simulation",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Authentication Dependencies
# ─────────────────────────────────────────────────────────────────────────────
def get_current_profile(request: Request) -> UserProfile:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    prof = get_authenticated_profile(token)
    if not prof:
        prof = profile_manager.get_profile("uzair")
        if not prof:
            profiles = profile_manager.list_profiles()
            if profiles:
                prof = profiles[0]
    if not prof:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not logged in")
    return prof


def get_current_profile_optional(request: Request) -> Optional[UserProfile]:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return get_authenticated_profile(token)


# ─────────────────────────────────────────────────────────────────────────────
# 3. HTML Pages & Gateway Probe
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/favicon.ico")
async def favicon_ico():
    """CORS-open SVG favicon used by GitHub Pages gateway live probe."""
    fav_path = STATIC_DIR / "img" / "favicon.svg"
    if fav_path.exists():
        return Response(
            content=fav_path.read_text(encoding="utf-8"),
            media_type="image/svg+xml",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Access-Control-Allow-Origin": "*",
            },
        )
    return Response(status_code=204)


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    """Clean Slate-950 passwordless profile selector (pure USD paper metrics)."""
    profile_manager.ensure_default_profiles()
    profiles_view = []
    for p in profile_manager.list_profiles():
        metrics = virtual_bot_engine.get_portfolio_metrics(p.profile_id)
        profiles_view.append({
            "profile_id": p.profile_id,
            "display_name": p.display_name,
            "avatar_initials": p.avatar_initials,
            "accent_color": p.accent_color,
            "active_symbol": p.active_symbol,
            "equity_usd": metrics["equity_usd"],
            "return_pct": metrics["return_pct"],
            "open_count": metrics["open_count"],
            "is_armed": metrics["is_armed"],
        })

    toronto_time = MarketHoursGuard.get_market_status(
        WealthsimpleCatalog.resolve_asset("SPY")
    ).get("toronto_time", "Toronto Active")

    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "profiles": profiles_view,
            "toronto_time": toronto_time,
        },
    )


@app.get("/", response_class=HTMLResponse)
async def index_page(request: Request):
    """Main TradeSense v10 Signals & Forward Paper Simulation app."""
    prof = get_current_profile_optional(request)
    if not prof:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    metrics = virtual_bot_engine.get_portfolio_metrics(prof.profile_id)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "profile": prof,
            "equity_usd": metrics["equity_usd"],
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Authentication Endpoints
# ─────────────────────────────────────────────────────────────────────────────
class SelectProfileRequest(BaseModel):
    profile_id: str


@app.post("/api/auth/select-profile")
async def select_profile(payload: SelectProfileRequest, response: Response):
    prof = profile_manager.get_profile(payload.profile_id)
    if not prof:
        profile_manager.ensure_default_profiles()
        prof = profile_manager.get_profile(payload.profile_id)
    if not prof:
        raise HTTPException(status_code=404, detail="Profile not found")

    token = create_session_token(prof.profile_id)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=False,
    )
    return {"status": "SUCCESS", "profile_id": prof.profile_id, "display_name": prof.display_name}


class CreateProfileRequest(BaseModel):
    display_name: str
    starting_usd: Optional[float] = Field(None, ge=100.0, le=1000000.0)
    starting_cad: Optional[float] = Field(None, ge=100.0, le=1000000.0)


@app.post("/api/auth/create-profile")
async def create_profile(payload: CreateProfileRequest, response: Response):
    clean_name = payload.display_name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Display name is required")

    cap = float(payload.starting_usd or payload.starting_cad or 10000.0)
    prof = profile_manager.create_profile(display_name=clean_name, starting_cad=cap, ws_tier="Core")
    token = create_session_token(prof.profile_id)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=False,
    )
    return {"status": "SUCCESS", "profile_id": prof.profile_id, "display_name": prof.display_name}


@app.post("/api/auth/logout")
async def logout(response: Response):
    response.delete_cookie(key=SESSION_COOKIE_NAME)
    return {"status": "SUCCESS"}


# ─────────────────────────────────────────────────────────────────────────────
# 5. Core 26-Symbol Signals Feed & Chart Endpoint
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/signals/feed")
async def get_signals_feed(
    asset_class: str = "ALL",
    signal: str = "ALL",
    trailing_mode: Optional[str] = None,
    force: bool = False,
    prof: UserProfile = Depends(get_current_profile),
):
    fx = get_usd_cad_fx()
    acct = db_manager.get_or_create_virtual_account(prof.profile_id)
    mode_use = (trailing_mode or acct.get("trailing_mode") or "SINGLE_LOT_TRAIL").upper().strip()
    if mode_use not in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT"):
        mode_use = "SINGLE_LOT_TRAIL"

    open_pos = db_manager.get_virtual_positions(prof.profile_id)
    held_set = {str(p["ticker"]).upper() for p in open_pos}

    signals = await asyncio.to_thread(
        SwingSignalEngine.scan_universe,
        asset_class=asset_class,
        signal_filter=signal,
        timeframe="AUTO",
        trailing_mode=mode_use,
        held_tickers=held_set,
        force_refresh=force,
        fx_usd_cad=fx,
    )

    buy_cnt = sum(1 for s in signals if s["signal"] in ("BUY", "STRONG_BUY"))
    sell_cnt = sum(1 for s in signals if s["signal"] == "SELL")
    wait_cnt = sum(1 for s in signals if s["signal"] == "WAIT")

    return {
        "signals": signals,
        "summary_counts": {
            "total": len(signals),
            "buy": buy_cnt,
            "sell": sell_cnt,
            "wait": wait_cnt,
        },
        "trailing_mode": mode_use,
        "bot_status": virtual_bot_engine.get_bot_status(prof.profile_id),
        "portfolio_kpi": virtual_bot_engine.get_portfolio_metrics(prof.profile_id),
        "market_clock": MarketHoursGuard.get_market_status(WealthsimpleCatalog.resolve_asset("SPY")),
        "display_currency": "USD",
        "fx_usd_cad": round(fx, 4),
    }


@app.get("/api/signals/{symbol}/chart")
async def get_signal_chart(
    symbol: str,
    timeframe: str = "AUTO",
    trailing_mode: Optional[str] = None,
    prof: UserProfile = Depends(get_current_profile),
):
    asset = WealthsimpleCatalog.resolve_asset(symbol)
    fx = get_usd_cad_fx()
    is_crypto = asset.category == "CRYPTO"

    req_tf = (timeframe or "AUTO").lower().strip()
    if req_tf == "auto":
        tf = "4h" if is_crypto else "1d"
    elif req_tf in ("1d", "4h", "1h", "15m"):
        tf = req_tf
    else:
        tf = "4h" if is_crypto else "1d"

    lookback = "90d" if tf == "4h" else ("60d" if tf == "1h" else ("15d" if tf == "15m" else "1y"))
    lake = DataLake()
    df_raw = await asyncio.to_thread(lake.fetch, asset.symbol, timeframe=tf, lookback=lookback)

    if not is_crypto and tf == "1d" and (df_raw is None or len(df_raw) < 45):
        df_1h = await asyncio.to_thread(lake.fetch, asset.symbol, timeframe="1h", lookback="60d")
        if df_1h is not None and len(df_1h) >= 20:
            df_raw = df_1h
            tf = "1h"

    if df_raw is None or len(df_raw) < 15:
        raise HTTPException(status_code=404, detail=f"Market history unavailable for {asset.symbol}")

    df_usd = df_raw.copy()
    if asset.currency == "CAD" and fx > 0:
        for col in ("Open", "High", "Low", "Close"):
            if col in df_usd.columns:
                df_usd[col] = df_usd[col].astype(float) / fx

    closes = df_usd["Close"].astype(float)
    highs = df_usd["High"].astype(float)
    lows = df_usd["Low"].astype(float)
    volumes = df_usd["Volume"].astype(float)

    chart_times: List[int] = [
        int(ts.timestamp()) if hasattr(ts, "timestamp") else idx
        for idx, ts in enumerate(df_usd.index)
    ]

    bars = [
        {
            "time": chart_times[i],
            "open": round(float(df_usd["Open"].iloc[i]), 4),
            "high": round(float(highs.iloc[i]), 4),
            "low": round(float(lows.iloc[i]), 4),
            "close": round(float(closes.iloc[i]), 4),
            "volume": float(volumes.iloc[i]),
        }
        for i in range(len(df_usd))
    ]

    ema9 = closes.ewm(span=9, adjust=False).mean()
    ema21 = closes.ewm(span=21, adjust=False).mean()
    indicators = {
        "ema9": [{"time": chart_times[i], "value": round(float(ema9.iloc[i]), 4)} for i in range(len(df_usd)) if not np.isnan(ema9.iloc[i])],
        "ema21": [{"time": chart_times[i], "value": round(float(ema21.iloc[i]), 4)} for i in range(len(df_usd)) if not np.isnan(ema21.iloc[i])],
    }

    acct = db_manager.get_or_create_virtual_account(prof.profile_id)
    mode_use = (trailing_mode or acct.get("trailing_mode") or "SINGLE_LOT_TRAIL").upper().strip()
    if mode_use not in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT"):
        mode_use = "SINGLE_LOT_TRAIL"

    open_pos = db_manager.get_virtual_positions(prof.profile_id)
    held_set = {str(p["ticker"]).upper() for p in open_pos}

    sig_obj = await asyncio.to_thread(
        SwingSignalEngine.generate_signal,
        asset.symbol,
        timeframe=tf,
        trailing_mode=mode_use,
        held_tickers=held_set,
        fx_usd_cad=fx,
        df_override=df_raw,
    )
    if sig_obj is None:
        raise HTTPException(status_code=500, detail=f"Signal computation failed for {asset.symbol}")

    sig_dict = sig_obj.to_dict()
    curr_px = float(closes.iloc[-1])
    prev_px = float(closes.iloc[-2]) if len(closes) > 1 else curr_px
    chg_pct = ((curr_px - prev_px) / max(prev_px, 1e-6)) * 100.0

    # Recommended 1.5% stop-risk USD allocation
    metrics = virtual_bot_engine.get_portfolio_metrics(prof.profile_id)
    sl_frac = max(sig_obj.stop_loss_pct / 100.0, 0.01)
    cap_frac = 0.10 if sig_obj.is_ipo_fallback else 0.20
    rec_alloc = min(
        (metrics["equity_usd"] * 0.015) / sl_frac,
        metrics["equity_usd"] * cap_frac,
        metrics["cash_usd"] * 0.96,
    )
    rec_alloc = max(0.0, round(rec_alloc, 2))

    # Open position enrichment if held
    held_pos = next((p for p in open_pos if p["ticker"].upper() == asset.symbol.upper()), None)
    open_pos_view = None
    if held_pos:
        e_p = float(held_pos["entry_price"])
        qty = float(held_pos["quantity"])
        ratchet = TrailingStopRatchet.evaluate_stop(
            entry_price=e_p,
            current_price=curr_px,
            initial_stop_price=float(held_pos["stop_p10"]),
            target_price=float(held_pos["target_p90"]),
            round_trip_fee_pct=0.26 if is_crypto else 0.08,
            atr=float(held_pos.get("atr_entry") or 0.0) or None,
            peak_price=float(held_pos.get("peak_price") or e_p),
            prev_stop_price=float(held_pos.get("active_stop_price") or held_pos["stop_p10"]),
            tp1_price=float(held_pos.get("tp1_price") or held_pos["predicted_p50"]),
            tp2_price=float(held_pos.get("tp2_price") or held_pos["target_p90"]),
            tp1_hit=bool(held_pos.get("tp1_hit", 0)),
            trailing_mode=str(held_pos.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            is_crypto=is_crypto,
        )
        open_pos_view = {
            "ticker": held_pos["ticker"],
            "quantity": round(qty, 6),
            "entry_price": round(e_p, 4),
            "current_price": round(curr_px, 4),
            "active_stop_price": ratchet["stop_price"],
            "peak_price": ratchet["peak_price"],
            "tp1_price": round(float(held_pos.get("tp1_price") or held_pos["predicted_p50"]), 4),
            "tp2_price": round(float(held_pos.get("tp2_price") or held_pos["target_p90"]), 4),
            "trailing_stage": ratchet["stage"],
            "trailing_mode": str(held_pos.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            "locked_profit_pct": ratchet["locked_profit_pct"],
            "unrealized_pnl_usd": round((curr_px - e_p) * qty, 2),
            "unrealized_pnl_pct": round(((curr_px - e_p) / max(e_p, 1e-6)) * 100.0, 2),
        }

    profile_manager.update_profile(prof.profile_id, active_symbol=asset.symbol, active_timeframe=tf)

    return {
        "symbol": asset.symbol,
        "asset": asset.to_dict(),
        "resolved_timeframe": sig_dict["timeframe"],
        "bars": bars,
        "indicators": indicators,
        "quote": {
            "price": round(curr_px, 4),
            "prev_price": round(prev_px, 4),
            "change_pct": round(chg_pct, 2),
            "time": chart_times[-1],
        },
        "trade_signal": sig_dict,
        "recommended_alloc_usd": rec_alloc,
        "open_position": open_pos_view,
        "market_clock": MarketHoursGuard.get_market_status(asset),
        "display_currency": "USD",
        "fx_usd_cad": round(fx, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. Forward Paper Simulation Portfolio, Execution & Leaderboard
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/simulation/portfolio")
async def get_simulation_portfolio(prof: UserProfile = Depends(get_current_profile)):
    fx = get_usd_cad_fx()
    account = virtual_bot_engine.get_portfolio_metrics(prof.profile_id)
    bot_status = virtual_bot_engine.get_bot_status(prof.profile_id)

    raw_open = db_manager.get_virtual_positions(prof.profile_id)
    open_positions = []
    for p in raw_open:
        e_p = float(p["entry_price"])
        c_p = float(p["current_price"])
        q_p = float(p["quantity"])
        act_sl = float(p.get("active_stop_price") or p["stop_p10"])
        peak_p = float(p.get("peak_price") or max(e_p, c_p))
        tp1_p = float(p.get("tp1_price") or p["predicted_p50"])
        tp2_p = float(p.get("tp2_price") or p["target_p90"])
        locked_pct = ((act_sl - e_p) / max(e_p, 1e-6)) * 100.0
        un_usd = (c_p - e_p) * q_p
        un_pct = ((c_p - e_p) / max(e_p, 1e-6)) * 100.0
        open_positions.append({
            "ticker": p["ticker"],
            "ws_symbol": p["ws_symbol"],
            "timeframe": str(p.get("timeframe") or "1D"),
            "quantity": round(q_p, 6),
            "entry_price": round(e_p, 4),
            "current_price": round(c_p, 4),
            "active_stop_price": round(act_sl, 4),
            "peak_price": round(peak_p, 4),
            "tp1_price": round(tp1_p, 4),
            "tp2_price": round(tp2_p, 4),
            "tp1_hit": bool(p.get("tp1_hit", 0)),
            "trailing_stage": str(p.get("trailing_stage") or "INITIAL"),
            "trailing_mode": str(p.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            "locked_profit_pct": round(locked_pct, 2),
            "unrealized_pnl_usd": round(un_usd, 2),
            "unrealized_pnl_pct": round(un_pct, 2),
            "realized_partial_usd": round(float(p.get("realized_partial_usd") or 0.0), 2),
            "opened_at": p.get("opened_at", ""),
        })

    closed_raw = db_manager.get_virtual_trades(prof.profile_id, limit=100)
    closed_trades = []
    for t in closed_raw:
        closed_trades.append({
            "ticker": t["ticker"],
            "side": t.get("side") or "BUY",
            "quantity": round(float(t["quantity"]), 6),
            "entry_price": round(float(t["entry_price"]), 4),
            "exit_price": round(float(t["exit_price"]), 4),
            "net_pnl_usd": round(float(t["net_pnl_cad"]), 2),
            "net_pnl_pct": round(float(t["net_pnl_pct"]), 2),
            "fees_usd": round(float(t["ws_fees_cad"]), 2),
            "exit_reason": t.get("exit_reason") or "CLOSED",
            "trailing_stage": t.get("trailing_stage") or "INITIAL",
            "opened_at": t.get("opened_at") or "",
            "closed_at": t.get("closed_at") or "",
        })

    leaderboard = []
    for p in profile_manager.list_profiles():
        m = virtual_bot_engine.get_portfolio_metrics(p.profile_id)
        leaderboard.append({
            "profile_id": p.profile_id,
            "display_name": p.display_name,
            "avatar_initials": p.avatar_initials,
            "accent_color": p.accent_color,
            "starting_usd": m["starting_usd"],
            "equity_usd": m["equity_usd"],
            "cash_usd": m["cash_usd"],
            "return_pct": m["return_pct"],
            "open_count": m["open_count"],
            "trades_count": m["trades_count"],
            "win_rate_pct": m["win_rate_pct"],
            "is_armed": m["is_armed"],
            "trailing_mode": m["trailing_mode"],
        })
    leaderboard.sort(key=lambda r: (r["return_pct"], r["equity_usd"]), reverse=True)

    return {
        "account": account,
        "bot_status": bot_status,
        "open_positions": open_positions,
        "closed_trades": closed_trades,
        "leaderboard": leaderboard,
        "display_currency": "USD",
        "fx_usd_cad": round(fx, 4),
    }


class SimulationBuyRequest(BaseModel):
    symbol: str
    capital_usd: Optional[float] = Field(None, ge=50.0, le=100000.0)
    trailing_mode: Optional[str] = None
    timeframe: str = "AUTO"


@app.post("/api/simulation/buy")
async def simulation_buy(
    payload: SimulationBuyRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    fx = get_usd_cad_fx()
    acct = db_manager.get_or_create_virtual_account(prof.profile_id)
    mode_use = (payload.trailing_mode or acct.get("trailing_mode") or "SINGLE_LOT_TRAIL").upper().strip()
    if mode_use not in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT"):
        mode_use = "SINGLE_LOT_TRAIL"

    open_pos = db_manager.get_virtual_positions(prof.profile_id)
    held_set = {str(p["ticker"]).upper() for p in open_pos}
    sig = await asyncio.to_thread(
        SwingSignalEngine.generate_signal,
        payload.symbol,
        timeframe=payload.timeframe,
        trailing_mode=mode_use,
        held_tickers=held_set,
        fx_usd_cad=fx,
    )
    if not sig:
        return {"status": "ERROR", "message": f"Unable to compute signal for {payload.symbol}."}
    if sig.signal == "SELL":
        return {"status": "ERROR", "message": f"Long-only guard: {sig.symbol} is SELL (no short selling)."}
    if sig.signal == "WAIT":
        return {"status": "ERROR", "message": f"{sig.symbol} is currently WAIT — waiting for Bull/Oversold confluence."}

    return virtual_bot_engine.execute_paper_signal(
        user_id=prof.profile_id,
        signal=sig.to_dict(),
        capital_usd=payload.capital_usd,
        trailing_mode=mode_use,
    )


class SimulationCloseRequest(BaseModel):
    ticker: str


@app.post("/api/simulation/close")
async def simulation_close(
    payload: SimulationCloseRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    fx = get_usd_cad_fx()
    return virtual_bot_engine.execute_paper_close(
        user_id=prof.profile_id,
        ticker=payload.ticker,
        exit_reason="MANUAL_CLOSE",
        fx_usd_cad=fx,
    )


class SimulationArmRequest(BaseModel):
    is_armed: bool


@app.post("/api/simulation/arm")
async def simulation_arm(
    payload: SimulationArmRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    db_manager.update_virtual_account(prof.profile_id, is_armed=payload.is_armed)
    virtual_bot_engine.log_event(prof.profile_id, "BOT_ARM", f"Paper simulation {'ARMED' if payload.is_armed else 'PAUSED'}.")
    return {"status": "SUCCESS", "is_armed": payload.is_armed}


class SimulationTrailingModeRequest(BaseModel):
    trailing_mode: str


@app.post("/api/simulation/trailing-mode")
async def simulation_trailing_mode(
    payload: SimulationTrailingModeRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    mode_norm = (payload.trailing_mode or "").upper().strip()
    if mode_norm not in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT"):
        raise HTTPException(status_code=400, detail="trailing_mode must be SINGLE_LOT_TRAIL or HYBRID_SCALE_OUT")
    db_manager.update_virtual_account(prof.profile_id, trailing_mode=mode_norm)
    virtual_bot_engine.log_event(prof.profile_id, "TRAILING_MODE", f"Default trailing mode set to {mode_norm}.")
    return {"status": "SUCCESS", "trailing_mode": mode_norm}


@app.post("/api/simulation/run-cycle")
async def simulation_run_cycle(prof: UserProfile = Depends(get_current_profile)):
    summary = await asyncio.to_thread(virtual_bot_engine.run_autonomous_bot_cycle)
    return {
        "status": "SUCCESS",
        "cycle": summary,
        "bot_status": virtual_bot_engine.get_bot_status(prof.profile_id),
        "account": virtual_bot_engine.get_portfolio_metrics(prof.profile_id),
        "open_positions": db_manager.get_virtual_positions(prof.profile_id),
    }


class SimulationResetRequest(BaseModel):
    starting_usd: float = Field(10000.0, ge=500.0, le=1000000.0)


@app.post("/api/simulation/reset")
async def simulation_reset(
    payload: SimulationResetRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    db_manager.reset_virtual_wallet(prof.profile_id, starting_cash=payload.starting_usd, clear_history=True)
    virtual_bot_engine.log_event(prof.profile_id, "RESET", f"Paper portfolio reset to ${payload.starting_usd:,.2f} USD.")
    return {
        "status": "SUCCESS",
        "account": virtual_bot_engine.get_portfolio_metrics(prof.profile_id),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. Verified 1-Year Zero-Lookahead Backtest Baseline Proof
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/backtest/summary")
async def get_backtest_summary(prof: UserProfile = Depends(get_current_profile)):
    if not BACKTEST_BASELINE_PATH.exists():
        raise HTTPException(status_code=404, detail="Backtest baseline report not found")
    data = json.loads(BACKTEST_BASELINE_PATH.read_text(encoding="utf-8"))
    return {
        "status": "SUCCESS",
        "display_currency": "USD",
        "long_only": True,
        **data,
    }
