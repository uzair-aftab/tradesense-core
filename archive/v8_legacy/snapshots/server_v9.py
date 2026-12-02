"""
TradeSense v7 — FastAPI Application Server & REST API
=====================================================
Powers the modern Slate-950 financial terminal:
  - Cookie-based authentication (zero ?user= URL clutter)
  - TradingView Lightweight Charts v4 backend feeds
  - Autonomous 60-second background trading bot task
  - Exact Wealthsimple fee schedule & CAD proxy routing
  - 8-Model ML/DL Quant Zoo evaluation & Split Conformal calibration
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.config import config
from src.data.data_feed import DataLake
from src.data.database import db_manager
from src.data.finbert_engine import finbert_engine
from src.data.finnhub_client import finnhub_client, fetch_fred_latest
from src.data.market_intel import MarketIntelligenceEngine, market_intel
from src.data.prediction_feed import prediction_feed
from src.data.profiles import UserProfile, profile_manager
from src.data.ws_catalog import WealthsimpleCatalog, WealthsimpleFeeSchedule
from src.models.model_zoo import MODEL_PRESETS, ModelZooEngine
from src.models.prediction_bot import prediction_bot_engine
from src.models.prediction_engine import EventProbabilityModel, PredictionAlphaScanner
from src.models.profit_engine import AlphaScanner, MarketHoursGuard, PositionRiskSizer, TrailingStopRatchet
from src.models.regime import RegimeClassifier
from src.models.signal_engine import SwingSignalEngine
from src.models.virtual_bot import virtual_bot_engine
from src.utils.health import health_check
from src.utils.logger import get_logger
from src.web.auth_cookie import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    get_authenticated_profile,
    verify_session_token,
)

logger = get_logger("hfp.web")


def _get_live_fx() -> float:
    """Return live USD/CAD FX rate with safe 1.39 fallback."""
    try:
        snap = market_intel.get_macro_pulse(force_refresh=False)
        fx = float(getattr(snap, "usd_cad", 1.39) or 1.39)
        return fx if fx > 0.5 else 1.39
    except Exception:
        return 1.39

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Background Bot Execution Task (Every 60s)
# ─────────────────────────────────────────────────────────────────────────────
async def _autonomous_bot_task():
    """Runs autonomous equity/crypto & prediction market bot cycles every 60s."""
    logger.info("Autonomous Virtual Bot background runner started (60s cycle).")
    while True:
        try:
            await asyncio.sleep(60)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, virtual_bot_engine.run_autonomous_bot_cycle)
            try:
                await loop.run_in_executor(None, prediction_bot_engine.run_prediction_cycle)
            except Exception as pred_exc:
                logger.warning("Prediction bot background cycle warning: %s", pred_exc)
        except asyncio.CancelledError:
            logger.info("Autonomous Virtual Bot background runner stopped.")
            break
        except Exception as exc:
            logger.warning("Error in autonomous bot background runner: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup & shutdown lifespan."""
    # Ensure database initialized and default profiles created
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
    version="7.0.0",
    description="Wealthsimple AI Alpha & Execution Platform",
    lifespan=lifespan,
)

# CORS Middleware (allows single-url gateway probe)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static and Templates mounting
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dependency: Get Authenticated Profile
# ─────────────────────────────────────────────────────────────────────────────
def get_current_profile(request: Request) -> UserProfile:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    prof = get_authenticated_profile(token)
    if not prof:
        # Fallback to default uzair profile if none exists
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
    """
    Serves favicon with full CORS and no-store headers.
    This enables the GitHub Pages gateway (uzair-aftab.github.io/trade-sense)
    to probe the laptop server online status with 100% accuracy!
    """
    fav_path = STATIC_DIR / "img" / "favicon.svg"
    if fav_path.exists():
        content = fav_path.read_text(encoding="utf-8")
        return Response(
            content=content,
            media_type="image/svg+xml",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Access-Control-Allow-Origin": "*",
            },
        )
    return Response(status_code=204)


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    """Clean Slate-950 passwordless profile selection portal."""
    profile_manager.ensure_default_profiles()
    profiles_raw = profile_manager.list_profiles()
    profiles_view = []

    for p in profiles_raw:
        acct = db_manager.get_or_create_virtual_account(p.profile_id)
        open_pos = db_manager.get_virtual_positions(p.profile_id)
        cash = float(acct.get("virtual_cash_cad", 10000.0))
        pos_val = sum(float(pos["quantity"]) * float(pos["current_price"]) for pos in open_pos)
        equity = cash + pos_val

        pred_acct = db_manager.get_or_create_prediction_account(p.profile_id)
        pred_open = db_manager.get_prediction_positions(p.profile_id)
        pred_cash = float(pred_acct.get("cash_usd", 500.0))
        pred_pos_val = sum(float(pp["contracts"]) * float(pp["current_price_usd"]) for pp in pred_open)
        pred_equity = round(pred_cash + pred_pos_val, 2)

        profiles_view.append({
            "profile_id": p.profile_id,
            "display_name": p.display_name,
            "avatar_initials": p.avatar_initials,
            "accent_color": p.accent_color,
            "ws_tier": p.ws_tier,
            "active_symbol": p.active_symbol,
            "active_timeframe": p.active_timeframe,
            "virtual_equity_cad": equity,
            "open_positions_count": len(open_pos),
            "predict_equity_usd": pred_equity,
            "predict_open_count": len(pred_open),
        })

    toronto_time = MarketHoursGuard.get_market_status(
        WealthsimpleCatalog.resolve_asset("SHOP.TO")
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
    """Main institutional terminal page (protected by session cookie)."""
    prof = get_current_profile_optional(request)
    if not prof:
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "profile": prof,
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
    starting_cad: float = 10000.0
    ws_tier: str = "Core"


@app.post("/api/auth/create-profile")
async def create_profile(payload: CreateProfileRequest, response: Response):
    clean_name = payload.display_name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Display name is required")

    prof = profile_manager.create_profile(
        display_name=clean_name,
        starting_cad=payload.starting_cad,
        ws_tier=payload.ws_tier,
    )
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
# 5. Asset Catalog & Preferences Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/catalog")
async def search_catalog(q: str = "", category: Optional[str] = None):
    results = WealthsimpleCatalog.search_assets(query=q, limit=20)
    if category and category != "ALL":
        results = [a for a in results if a.category == category]
    return {"assets": [a.to_dict() for a in results]}


class PreferencesUpdate(BaseModel):
    active_symbol: Optional[str] = None
    active_timeframe: Optional[str] = None
    horizon_bars: Optional[int] = None
    model_preset: Optional[str] = None
    selected_models: Optional[List[str]] = None
    blending_mode: Optional[str] = None
    ws_tier: Optional[str] = None
    usd_account_active: Optional[bool] = None
    use_proxy_route: Optional[bool] = None


@app.post("/api/preferences")
async def update_preferences(
    payload: PreferencesUpdate,
    prof: UserProfile = Depends(get_current_profile),
):
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    updated = profile_manager.update_profile(prof.profile_id, **updates)
    return {"status": "SUCCESS", "profile": updated.to_dict() if updated else prof.to_dict()}


# ─────────────────────────────────────────────────────────────────────────────
# 6. Core Workspace Payload Endpoint (0ms Reactivity)
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/workspace")
async def get_workspace(
    retrain: bool = False,
    prof: UserProfile = Depends(get_current_profile),
):
    sym = prof.active_symbol
    primary_asset, exec_asset, is_proxied = WealthsimpleCatalog.get_execution_route(sym, use_proxy=prof.use_proxy_route)

    # 1. Market clock & wrapper rules
    market_clock = MarketHoursGuard.get_market_status(primary_asset)

    # 2. Fee estimate
    alloc_cad = 500.0
    direct_fee = WealthsimpleFeeSchedule.calculate_fee(primary_asset, alloc_cad, prof.ws_tier, prof.usd_account_active)
    exec_fee = WealthsimpleFeeSchedule.calculate_fee(exec_asset, alloc_cad, prof.ws_tier, prof.usd_account_active)
    proxy_savings = direct_fee.fee_cad_on_notional - exec_fee.fee_cad_on_notional

    # 3. Ingest OHLCV bars and standardize pricing to USD everywhere
    fx = _get_live_fx()
    tf = prof.active_timeframe
    lookback = "90d" if tf == "4h" else ("60d" if tf == "1h" else ("15d" if tf == "15m" else "1y"))
    df = DataLake().pipeline(sym, timeframe=tf, lookback=lookback, include_sentiment=False, normalise=False)

    if df is None or len(df) < 25:
        # Emergency fallback to daily if intraday unavailable off-hours
        df = DataLake().pipeline(sym, timeframe="1d", lookback="1y", include_sentiment=False, normalise=False)

    if df is None or len(df) < 5:
        raise HTTPException(status_code=500, detail=f"Failed to fetch market data for {sym}")

    if primary_asset.currency == "CAD":
        df = df.copy()
        for col in ("Open", "High", "Low", "Close"):
            if col in df.columns:
                df[col] = df[col].astype(float) / fx

    curr_price = float(df["Close"].iloc[-1])
    prev_price = float(df["Close"].iloc[-2]) if len(df) > 1 else curr_price
    change_pct = ((curr_price - prev_price) / max(prev_price, 1e-4)) * 100.0

    # 4. Indicators computation for chart overlays
    closes = df["Close"].astype(float)
    highs = df["High"].astype(float)
    lows = df["Low"].astype(float)
    volumes = df["Volume"].astype(float)

    # Generate Unix seconds times
    chart_times = []
    for ts in df.index:
        if hasattr(ts, "timestamp"):
            chart_times.append(int(ts.timestamp()))
        else:
            chart_times.append(int(len(chart_times)))

    bars_list = []
    for i in range(len(df)):
        bars_list.append({
            "time": chart_times[i],
            "open": round(float(df["Open"].iloc[i]), 4),
            "high": round(float(highs.iloc[i]), 4),
            "low": round(float(lows.iloc[i]), 4),
            "close": round(float(closes.iloc[i]), 4),
            "volume": float(volumes.iloc[i]),
        })

    # Indicators
    ema9_vals = closes.ewm(span=9, adjust=False).mean()
    ema21_vals = closes.ewm(span=21, adjust=False).mean()
    roll20_vol = volumes.rolling(20, min_periods=3).sum().replace(0, 1.0)
    roll20_pv = (closes * volumes).rolling(20, min_periods=3).sum()
    vwap_vals = roll20_pv / roll20_vol
    bb_mean = closes.rolling(20, min_periods=5).mean()
    bb_std = closes.rolling(20, min_periods=5).std().replace(0, 1e-6)
    bb_up = bb_mean + 2 * bb_std
    bb_low = bb_mean - 2 * bb_std

    indicators = {
        "ema9": [{"time": chart_times[i], "value": round(float(ema9_vals.iloc[i]), 4)} for i in range(len(df)) if not np.isnan(ema9_vals.iloc[i])],
        "ema21": [{"time": chart_times[i], "value": round(float(ema21_vals.iloc[i]), 4)} for i in range(len(df)) if not np.isnan(ema21_vals.iloc[i])],
        "vwap": [{"time": chart_times[i], "value": round(float(vwap_vals.iloc[i]), 4)} for i in range(len(df)) if not np.isnan(vwap_vals.iloc[i])],
        "bb_upper": [{"time": chart_times[i], "value": round(float(bb_up.iloc[i]), 4)} for i in range(len(df)) if not np.isnan(bb_up.iloc[i])],
        "bb_lower": [{"time": chart_times[i], "value": round(float(bb_low.iloc[i]), 4)} for i in range(len(df)) if not np.isnan(bb_low.iloc[i])],
    }

    # 5. Regime classification & 8-Model ML/DL Quant Zoo evaluation
    regime_ctx = RegimeClassifier().classify(df)
    active_models = prof.selected_models if (prof.model_preset == "CUSTOM" and prof.selected_models) else MODEL_PRESETS.get(prof.model_preset, {}).get("models")
    zoo_res = ModelZooEngine.train_and_evaluate(
        df=df,
        asset=primary_asset,
        active_model_ids=active_models,
        horizon_bars=prof.horizon_bars,
        blending_mode=prof.blending_mode,
        force_retrain=retrain,
    )

    cons_p10 = zoo_res["consensus_p10"]
    cons_p50 = zoo_res["consensus_p50"]
    cons_p90 = zoo_res["consensus_p90"]
    exp_ret_pct = zoo_res["exp_return_pct"]
    denoising_audit = zoo_res.get("denoising_audit", {})
    oos_skill = float(denoising_audit.get("ensemble_oos_skill_pct", 0.0))

    if regime_ctx.cash_preservation_active:
        direction = "BEARISH" if exp_ret_pct < -0.10 else "NEUTRAL (CASH LOCK)"
        direction_reason = f"Bear Trend Cash Lock ({regime_ctx.reason})"
    elif oos_skill < 0.0:
        direction = "NEUTRAL (NO EDGE)"
        direction_reason = f"OOS Skill {oos_skill:+.1f}% vs Random Walk — directional call suppressed to prevent overfit signals"
    elif exp_ret_pct >= 0.35:
        direction = "BULLISH"
        direction_reason = f"Denoised OOS Skill {oos_skill:+.1f}% · {regime_ctx.regime.value}"
    elif exp_ret_pct <= -0.35:
        direction = "BEARISH"
        direction_reason = f"Denoised OOS Skill {oos_skill:+.1f}% · {regime_ctx.regime.value}"
    else:
        direction = "NEUTRAL"
        direction_reason = f"Forecast move ({exp_ret_pct:+.2f}%) inside noise/spread threshold (±0.35%)"

    # Forecast path projection for chart
    last_t = chart_times[-1]
    step_sec = (chart_times[-1] - chart_times[-2]) if len(chart_times) > 1 else 3600
    forecast_path = [
        {"time": last_t, "value": curr_price},
        {"time": last_t + step_sec * prof.horizon_bars, "value": cons_p50},
    ]

    # 6. Order ticket & Quarter-Kelly sizing (normalized cleanly to USD display)
    acct = db_manager.get_or_create_virtual_account(prof.profile_id)
    virtual_cash = float(acct["virtual_cash_cad"])
    open_pos = db_manager.get_virtual_positions(prof.profile_id)
    pos_val = sum(float(p["quantity"]) * float(p["current_price"]) for p in open_pos)
    total_equity = virtual_cash + pos_val

    proxy_cad_note = None
    if is_proxied:
        df_exec = DataLake().pipeline(exec_asset.symbol, timeframe=tf, lookback="15d", include_sentiment=False, normalise=False)
        raw_exec = float(df_exec["Close"].iloc[-1]) if (df_exec is not None and len(df_exec)) else curr_price
        if exec_asset.currency == "CAD" and raw_exec > 0:
            proxy_cad_note = f"WS TSX Quote: ${raw_exec:,.2f} CAD"
            exec_price = raw_exec / fx
        else:
            exec_price = raw_exec
        exec_p10 = exec_price * (1.0 + (cons_p10 - curr_price) / curr_price)
        exec_p50 = exec_price * (1.0 + (cons_p50 - curr_price) / curr_price)
        exec_p90 = exec_price * (1.0 + (cons_p90 - curr_price) / curr_price)
    else:
        exec_price = curr_price
        exec_p10 = cons_p10
        exec_p50 = cons_p50
        exec_p90 = cons_p90

    active_hit_rates = [m["hit_rate_pct"] for m in zoo_res["all_model_results"] if m.get("is_active")]
    consensus_hit_rate = float(np.mean(active_hit_rates)) if active_hit_rates else 60.0

    sizer_res = PositionRiskSizer.calculate_position_size(
        total_equity_cad=total_equity,
        current_price=exec_price,
        p10_stop=exec_p10,
        p90_target=exec_p90,
        hit_rate_pct=consensus_hit_rate,
        round_trip_fee_pct=exec_fee.round_trip_total_pct,
    )

    ticket_alloc = 500.0
    ticket_shares = ticket_alloc / exec_price if exec_price > 0 else 0.0

    # 7. Walk-forward efficiency evaluation
    efficiency_summary = virtual_bot_engine.evaluate_pair_efficiency(
        df=df,
        asset=primary_asset,
        timeframe=tf,
        horizon_bars=prof.horizon_bars,
        use_proxy=prof.use_proxy_route,
        starting_cad=10000.0,
    )

    # 8. Active open position for this ticker & all open trailing positions
    held_tickers_set = {str(p["ticker"]).upper() for p in open_pos}
    trade_sig_obj = await asyncio.to_thread(
        SwingSignalEngine.generate_signal,
        sym,
        timeframe="AUTO",
        trailing_mode="SINGLE_LOT_TRAIL",
        held_tickers=held_tickers_set,
        ws_tier=prof.ws_tier,
        usd_account_active=prof.usd_account_active,
        fx_usd_cad=fx,
        df_override=df if (primary_asset.currency == "USD" and tf in ("1d", "4h")) else None,
    )
    trade_signal_dict = trade_sig_obj.to_dict() if trade_sig_obj else None

    active_virtual_pos = next((p for p in open_pos if p["ticker"] in (sym, exec_asset.symbol)), None)
    active_pos_dict = None
    if active_virtual_pos:
        pos_entry = float(active_virtual_pos["entry_price"])
        pos_qty = float(active_virtual_pos["quantity"])
        pos_mark = curr_price if active_virtual_pos["ticker"] == sym else exec_price
        unrealized_cad = (pos_mark - pos_entry) * pos_qty
        unrealized_pct = ((pos_mark - pos_entry) / max(pos_entry, 1e-4)) * 100.0
        pos_is_crypto = primary_asset.category == "CRYPTO"

        ratchet_info = TrailingStopRatchet.evaluate_stop(
            entry_price=pos_entry,
            current_price=pos_mark,
            initial_stop_price=float(active_virtual_pos["stop_p10"]),
            target_price=float(active_virtual_pos["target_p90"]),
            atr=float(active_virtual_pos.get("atr_entry") or 0.0) or None,
            peak_price=float(active_virtual_pos.get("peak_price") or pos_entry),
            prev_stop_price=float(active_virtual_pos.get("active_stop_price") or active_virtual_pos["stop_p10"]),
            tp1_price=float(active_virtual_pos.get("tp1_price") or active_virtual_pos["predicted_p50"]),
            tp2_price=float(active_virtual_pos.get("tp2_price") or active_virtual_pos["target_p90"]),
            tp1_hit=bool(active_virtual_pos.get("tp1_hit", 0)),
            trailing_mode=str(active_virtual_pos.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            is_crypto=pos_is_crypto,
        )

        active_pos_dict = {
            "ticker": active_virtual_pos["ticker"],
            "ws_symbol": active_virtual_pos["ws_symbol"],
            "quantity": pos_qty,
            "entry_price": pos_entry,
            "current_price": pos_mark,
            "stop_p10": ratchet_info["stop_price"],
            "active_stop_price": ratchet_info["stop_price"],
            "peak_price": ratchet_info["peak_price"],
            "tp1_price": float(active_virtual_pos.get("tp1_price") or active_virtual_pos["predicted_p50"]),
            "tp2_price": float(active_virtual_pos.get("tp2_price") or active_virtual_pos["target_p90"]),
            "target_p90": float(active_virtual_pos["target_p90"]),
            "trailing_stage": ratchet_info.get("stage", active_virtual_pos.get("trailing_stage", "INITIAL")),
            "trailing_mode": str(active_virtual_pos.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            "tp1_hit": bool(active_virtual_pos.get("tp1_hit", 0)),
            "unrealized_pnl_cad": round(unrealized_cad, 2),
            "unrealized_pnl_pct": round(unrealized_pct, 2),
            "stop_status_desc": ratchet_info["desc"],
        }

    all_open_views = []
    for p in open_pos:
        e_p = float(p["entry_price"])
        c_p = float(p["current_price"])
        q_p = float(p["quantity"])
        un_usd = (c_p - e_p) * q_p
        un_pct = ((c_p - e_p) / max(e_p, 1e-4)) * 100.0
        all_open_views.append({
            "ticker": p["ticker"],
            "ws_symbol": p["ws_symbol"],
            "quantity": round(q_p, 4),
            "entry_price": round(e_p, 4),
            "current_price": round(c_p, 4),
            "active_stop_price": round(float(p.get("active_stop_price") or p["stop_p10"]), 4),
            "peak_price": round(float(p.get("peak_price") or max(e_p, c_p)), 4),
            "tp1_price": round(float(p.get("tp1_price") or p["predicted_p50"]), 4),
            "tp2_price": round(float(p.get("tp2_price") or p["target_p90"]), 4),
            "trailing_stage": str(p.get("trailing_stage") or "INITIAL"),
            "trailing_mode": str(p.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            "tp1_hit": bool(p.get("tp1_hit", 0)),
            "unrealized_pnl_usd": round(un_usd, 2),
            "unrealized_pnl_pct": round(un_pct, 2),
        })

    return {
        "symbol": primary_asset.symbol,
        "display_currency": "USD",
        "fx_usd_cad": round(fx, 4),
        "profile": prof.to_dict(),
        "asset": primary_asset.to_dict(),
        "exec_asset": exec_asset.to_dict(),
        "is_proxied": is_proxied,
        "market_clock": market_clock,
        "regime": regime_ctx.to_dict(),
        "denoising_audit": denoising_audit,
        "quote": {
            "price": round(curr_price, 4),
            "prev_price": round(prev_price, 4),
            "change_pct": round(change_pct, 2),
            "time": chart_times[-1],
        },
        "bars": bars_list,
        "indicators": indicators,
        "consensus": {
            "direction": direction,
            "direction_reason": direction_reason,
            "exp_return_pct": exp_ret_pct,
            "p10": cons_p10,
            "p50": cons_p50,
            "p90": cons_p90,
            "conformal_pad_pct": zoo_res.get("conformal_pad_pct", 1.8),
        },
        "trade_signal": trade_signal_dict,
        "forecast_cone": {
            "path": forecast_path,
        },
        "model_results": zoo_res["all_model_results"],
        "feature_importance": zoo_res.get("feature_importance", []),
        "order_ticket": {
            "exec_symbol": exec_asset.ws_display_symbol,
            "exec_price": round(exec_price, 4),
            "limit_entry": round(exec_price, 4),
            "take_profit_p90": round(exec_p90, 4),
            "stop_loss_p10": round(exec_p10, 4),
            "recommended_shares": round(ticket_shares, 4),
            "quarter_kelly_cad": round(sizer_res.recommended_cad, 2),
            "dollar_risk_at_stop": round(sizer_res.dollar_risk_at_stop, 2),
            "fee_estimate": exec_fee.to_dict(),
            "proxy_cad_note": proxy_cad_note,
            "proxy_savings_badge": f"Saves ~${(proxy_savings / fx):,.2f} USD round-trip vs direct trading" if proxy_savings > 0.05 else None,
        },
        "virtual_bot": {
            "is_armed": bool(acct.get("is_armed", 1)),
            "virtual_cash_cad": round(virtual_cash, 2),
            "total_equity_cad": round(total_equity, 2),
            "active_position": active_pos_dict,
            "all_open_positions": all_open_views,
            "bot_status": virtual_bot_engine.get_bot_status(prof.profile_id),
            "efficiency_summary": efficiency_summary.to_dict(),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. Alpha Scanner, v9 Signals Feed & News Wire Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/signals/feed")
async def get_signals_feed(
    asset_class: str = "ALL",
    signal: str = "ALL",
    timeframe: str = "AUTO",
    trailing_mode: str = "SINGLE_LOT_TRAIL",
    force: bool = False,
    prof: UserProfile = Depends(get_current_profile),
):
    fx = _get_live_fx()
    open_pos = db_manager.get_virtual_positions(prof.profile_id)
    held_set = {str(p["ticker"]).upper() for p in open_pos}
    signals = await asyncio.to_thread(
        SwingSignalEngine.scan_universe,
        asset_class=asset_class,
        signal_filter=signal,
        timeframe=timeframe,
        trailing_mode=trailing_mode,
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
        "bot_status": virtual_bot_engine.get_bot_status(prof.profile_id),
        "display_currency": "USD",
        "fx_usd_cad": round(fx, 4),
    }


@app.get("/api/scanner")
async def get_scanner_opportunities(
    force: bool = False,
    prof: UserProfile = Depends(get_current_profile),
):
    fx = _get_live_fx()
    opps = await asyncio.to_thread(
        AlphaScanner.scan_opportunities,
        force_refresh=force,
        ws_tier=prof.ws_tier,
        usd_account_active=prof.usd_account_active,
    )

    opp_dicts = []
    for o in opps:
        od = o.to_dict()
        asset_meta = WealthsimpleCatalog.resolve_asset(o.symbol)
        if asset_meta.currency == "CAD":
            od["current_price"] = round(float(o.current_price) / fx, 2)
            od["target_price"] = round(float(o.target_price) / fx, 2)
            od["p10_stop"] = round(float(o.p10_stop) / fx, 2)
        od["currency"] = "USD"
        opp_dicts.append(od)

    intel = MarketIntelligenceEngine()
    intel_rep = await asyncio.to_thread(intel.get_asset_intelligence, prof.active_symbol)
    articles = [
        {"title": a.title, "source": getattr(a, "publisher", "Wire"), "url": a.url, "catalyst": a.catalyst_tag}
        for a in (intel_rep.articles or [])
    ]

    return {
        "opportunities": opp_dicts,
        "display_currency": "USD",
        "fx_usd_cad": round(fx, 4),
        "news_articles": articles,
        "news_sentiment": intel_rep.sentiment_score,
        "dominant_catalyst": intel_rep.dominant_catalyst,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. Virtual Bot & Real Fills Actions
# ─────────────────────────────────────────────────────────────────────────────
class BotArmRequest(BaseModel):
    is_armed: bool


@app.post("/api/bot/arm")
async def toggle_bot_arm(
    payload: BotArmRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    db_manager.update_virtual_account(prof.profile_id, is_armed=1 if payload.is_armed else 0)
    return {"status": "SUCCESS", "is_armed": payload.is_armed}


class PaperBuyRequest(BaseModel):
    symbol: str
    capital_cad: float = 500.0
    use_proxy: bool = True


@app.post("/api/bot/paper-buy")
async def execute_paper_buy_endpoint(
    payload: PaperBuyRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    res = virtual_bot_engine.execute_paper_buy(
        user_id=prof.profile_id,
        symbol=payload.symbol,
        capital_cad=payload.capital_cad,
        use_proxy=payload.use_proxy,
    )
    return res


class PaperSignalRequest(BaseModel):
    symbol: str
    capital_usd: Optional[float] = Field(None, ge=50.0, le=50000.0)
    trailing_mode: str = "SINGLE_LOT_TRAIL"
    timeframe: str = "AUTO"


@app.post("/api/bot/paper-signal")
async def execute_paper_signal_endpoint(
    payload: PaperSignalRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    fx = _get_live_fx()
    open_pos = db_manager.get_virtual_positions(prof.profile_id)
    held_set = {str(p["ticker"]).upper() for p in open_pos}
    sig = await asyncio.to_thread(
        SwingSignalEngine.generate_signal,
        payload.symbol,
        timeframe=payload.timeframe,
        trailing_mode=payload.trailing_mode,
        held_tickers=held_set,
        ws_tier=prof.ws_tier,
        usd_account_active=prof.usd_account_active,
        fx_usd_cad=fx,
    )
    if not sig:
        return {"status": "ERROR", "message": f"Unable to compute signal for {payload.symbol}."}
    sig_dict = sig.to_dict()
    if sig.signal == "SELL":
        if sig.symbol.upper() in held_set:
            return virtual_bot_engine.execute_paper_close(prof.profile_id, sig.symbol, exit_reason="SELL_SIGNAL_EXIT", fx_usd_cad=fx)
        return {"status": "ERROR", "message": f"Long-only mode: {sig.symbol} signal is SELL (Stay Cash) and no long is open."}
    return virtual_bot_engine.execute_paper_signal(
        user_id=prof.profile_id,
        signal=sig_dict,
        capital_usd=payload.capital_usd,
        trailing_mode=payload.trailing_mode,
    )


@app.post("/api/bot/run-cycle")
async def trigger_swing_bot_cycle(prof: UserProfile = Depends(get_current_profile)):
    summary = await asyncio.to_thread(virtual_bot_engine.run_autonomous_bot_cycle)
    open_pos = db_manager.get_virtual_positions(prof.profile_id)
    acct = db_manager.get_or_create_virtual_account(prof.profile_id)
    return {
        "status": "SUCCESS",
        "cycle": summary,
        "bot_status": virtual_bot_engine.get_bot_status(prof.profile_id),
        "virtual_cash_usd": round(float(acct["virtual_cash_cad"]), 2),
        "open_positions": open_pos,
    }


class PaperCloseRequest(BaseModel):
    ticker: str


@app.post("/api/bot/paper-close")
async def execute_paper_close_endpoint(
    payload: PaperCloseRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    res = virtual_bot_engine.execute_paper_close(
        user_id=prof.profile_id,
        ticker=payload.ticker,
        exit_reason="MANUAL_CLOSE",
    )
    return res


class ResetWalletRequest(BaseModel):
    starting_cad: float = 10000.0


@app.post("/api/bot/reset-wallet")
async def reset_wallet(
    payload: ResetWalletRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    db_manager.reset_virtual_portfolio(prof.profile_id, starting_cash=payload.starting_cad)
    return {"status": "SUCCESS", "virtual_cash_cad": payload.starting_cad}


# Real Wealthsimple mobile fill logger
class RealTradeOpenRequest(BaseModel):
    ticker: str
    entry_price: float
    quantity: float
    target_price: float
    stop_price: float


@app.post("/api/real-trades/open")
async def log_real_trade_open(
    payload: RealTradeOpenRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    tx_id = f"WS_{prof.profile_id[:2].upper()}_{int(asyncio.get_event_loop().time() * 1000) % 1000000}"
    capital = payload.entry_price * payload.quantity
    db_manager.save_real_ws_position({
        "tx_id": tx_id,
        "profile_id": prof.profile_id,
        "ticker": payload.ticker,
        "ws_symbol": payload.ticker.split(".")[0],
        "route_type": "DIRECT",
        "status": "OPEN",
        "entry_price": payload.entry_price,
        "current_price": payload.entry_price,
        "quantity": payload.quantity,
        "capital_cad": capital,
        "target_price": payload.target_price,
        "stop_price": payload.stop_price,
    })
    return {"status": "SUCCESS", "tx_id": tx_id}


class RealTradeCloseRequest(BaseModel):
    tx_id: str
    exit_price: float


@app.post("/api/real-trades/close")
async def log_real_trade_close(payload: RealTradeCloseRequest):
    db_manager.close_real_ws_position(
        tx_id=payload.tx_id,
        exit_price=payload.exit_price,
        exit_reason="MANUAL_CLOSE",
    )
    return {"status": "SUCCESS"}


# ─────────────────────────────────────────────────────────────────────────────
# 9. Portfolios & Multi-Account Leaderboard Endpoint
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/portfolios")
async def get_portfolios(prof: UserProfile = Depends(get_current_profile)):
    all_profiles = profile_manager.list_profiles()
    leaderboard = []

    for p in all_profiles:
        acct = db_manager.get_or_create_virtual_account(p.profile_id)
        open_pos = db_manager.get_virtual_positions(p.profile_id)
        closed_trades = db_manager.get_virtual_trades(p.profile_id, limit=500)
        real_trades = db_manager.get_real_ws_positions(p.profile_id, status="OPEN") + db_manager.get_real_ws_positions(p.profile_id, status="CLOSED")

        starting = float(acct.get("starting_virtual_cad", 10000.0))
        cash = float(acct.get("virtual_cash_cad", 10000.0))
        pos_val = sum(float(pos["quantity"]) * float(pos["current_price"]) for pos in open_pos)
        equity = cash + pos_val
        net_ret = ((equity - starting) / max(starting, 1.0)) * 100.0

        leaderboard.append({
            "profile_id": p.profile_id,
            "display_name": p.display_name,
            "ws_tier": p.ws_tier,
            "starting_cad": starting,
            "current_equity_cad": round(equity, 2),
            "net_return_pct": round(net_ret, 2),
            "open_virtual_count": len(open_pos),
            "completed_trades_count": len(closed_trades),
            "real_ws_trades_count": len(real_trades),
        })

    leaderboard.sort(key=lambda x: x["net_return_pct"], reverse=True)

    # Active user's positions & history
    user_open_pos = db_manager.get_virtual_positions(prof.profile_id)
    open_pos_views = []
    for pos in user_open_pos:
        entry = float(pos["entry_price"])
        curr = float(pos["current_price"])
        qty = float(pos["quantity"])
        pnl = (curr - entry) * qty
        pct = ((curr - entry) / max(entry, 1e-4)) * 100.0
        open_pos_views.append({
            "ticker": pos["ticker"],
            "ws_symbol": pos["ws_symbol"],
            "quantity": qty,
            "entry_price": entry,
            "current_price": curr,
            "stop_p10": float(pos["stop_p10"]),
            "active_stop_price": float(pos.get("active_stop_price") or pos["stop_p10"]),
            "peak_price": float(pos.get("peak_price") or max(entry, curr)),
            "tp1_price": float(pos.get("tp1_price") or pos["predicted_p50"]),
            "tp2_price": float(pos.get("tp2_price") or pos["target_p90"]),
            "target_p90": float(pos["target_p90"]),
            "trailing_stage": str(pos.get("trailing_stage") or "INITIAL"),
            "trailing_mode": str(pos.get("trailing_mode") or "SINGLE_LOT_TRAIL"),
            "unrealized_pnl_cad": round(pnl, 2),
            "unrealized_pnl_pct": round(pct, 2),
        })

    completed_trades = db_manager.get_virtual_trades(prof.profile_id, limit=100)
    real_positions = db_manager.get_real_ws_history(prof.profile_id, limit=50)

    # Telemetry
    telemetry = health_check.run_all()

    return {
        "leaderboard": leaderboard,
        "open_virtual_positions": open_pos_views,
        "completed_virtual_trades": completed_trades,
        "real_ws_positions": real_positions,
        "prediction_portfolio": prediction_bot_engine.get_portfolio_summary(prof.profile_id),
        "prediction_leaderboard": prediction_bot_engine.get_predict_leaderboard(),
        "telemetry": telemetry,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 10. TradeSense v8 — Prediction Markets (Wealthsimple Predict / Kalshi) API
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/predictions/macro-calendar")
async def get_prediction_macro_calendar(force: bool = False):
    items = prediction_feed.get_macro_calendar(force_refresh=force)
    return {
        "calendar": items,
        "finbert_status": finbert_engine.get_status(),
        "finnhub_active": finnhub_client.is_configured(),
        "fred_active": config.has_fred_key(),
    }


@app.get("/api/predictions/markets")
async def get_prediction_markets(
    category: str = "ALL",
    ws_only: bool = True,
    q: str = "",
    force: bool = False,
    prof: UserProfile = Depends(get_current_profile),
):
    acct = db_manager.get_or_create_prediction_account(prof.profile_id)
    bankroll = float(acct.get("cash_usd", 500.0))
    scan = PredictionAlphaScanner.scan_markets(
        category=category,
        ws_eligible_only=ws_only,
        search_q=q,
        force_refresh=force,
        bankroll_usd=max(bankroll, 50.0),
    )
    return scan


@app.get("/api/predictions/event/{event_ticker}")
async def get_prediction_event_detail(
    event_ticker: str,
    market_ticker: Optional[str] = None,
    lookback: int = 14,
    prof: UserProfile = Depends(get_current_profile),
):
    detail = prediction_feed.fetch_event_detail(event_ticker)
    if detail.get("error"):
        raise HTTPException(status_code=404, detail=detail["error"])

    mkts = detail["markets"]
    acct = db_manager.get_or_create_prediction_account(prof.profile_id)
    bankroll = max(float(acct.get("cash_usd", 500.0)), 50.0)
    macro_pulse = market_intel.get_macro_pulse(force_refresh=False)
    fx_rate = float(getattr(macro_pulse, "usd_cad", 1.39) or 1.39)

    intel_rep = market_intel.get_macro_topic_intelligence(
        detail.get("domain", "FED_RATES"),
        detail.get("keywords"),
    )
    articles = intel_rep.articles or []

    # Choose active market cleanly (requested or highest-prob tradable outcome)
    selected_mkt = None
    if market_ticker:
        for m in mkts:
            if m.market_ticker == market_ticker:
                selected_mkt = m
                break
    if selected_mkt is None and mkts:
        tradable = [m for m in mkts if 0.03 <= m.yes_ask <= 0.95]
        selected_mkt = tradable[0] if tradable else mkts[0]

    orderbook = prediction_feed.fetch_orderbook(selected_mkt.market_ticker) if selected_mkt else {}
    candlesticks = (
        prediction_feed.fetch_candlesticks(detail["series_ticker"], selected_mkt.market_ticker, lookback_days=lookback)
        if selected_mkt
        else []
    )

    # Evaluate every child outcome market inside the event
    eval_outcomes: List[Dict[str, Any]] = []
    selected_eval: Optional[Dict[str, Any]] = None
    for m in mkts:
        ob = orderbook if (selected_mkt and m.market_ticker == selected_mkt.market_ticker) else None
        q_anchor = None
        if m.domain == "FINANCIALS" and m.underlying_yf_symbol:
            q_anchor = EventProbabilityModel.compute_financial_strike_anchor(m.underlying_yf_symbol, m.outcome_label)
        ev_res = EventProbabilityModel.evaluate_market(
            market=m,
            orderbook=ob,
            macro_articles=articles,
            quant_anchor_prob=q_anchor,
            macro_pulse=macro_pulse,
            fx_usd_cad=fx_rate,
            bankroll_usd=bankroll,
        )
        eval_outcomes.append(ev_res)
        if selected_mkt and m.market_ticker == selected_mkt.market_ticker:
            selected_eval = ev_res

    # Directional polarity scores per news article for the selected outcome
    sel_hint = f"{detail['title']} {selected_mkt.outcome_label if selected_mkt else ''}"
    pol = finbert_engine.score_macro_polarity(
        [a.title for a in articles],
        domain=detail.get("domain", "FED_RATES"),
        outcome_hint=sel_hint,
    )
    enriched_news = []
    for a, p_row in zip(articles, pol.get("article_scores") or []):
        enriched_news.append({
            "title": a.title,
            "publisher": a.publisher,
            "published_ago": a.published_ago,
            "url": a.url,
            "catalyst": a.catalyst_tag,
            "finbert_pos": round(float(p_row.get("positive", 0.0)) * 100.0, 1),
            "finbert_neg": round(float(p_row.get("negative", 0.0)) * 100.0, 1),
            "finbert_neu": round(float(p_row.get("neutral", 1.0)) * 100.0, 1),
            "net_score": round(float(p_row.get("net_score", 0.0)), 2),
            "directional_shift": round(float(p_row.get("directional_shift", 0.0)), 2),
            "backend": p_row.get("backend", a.sentiment_backend),
        })

    # Optional FRED context if user configured FRED_API_KEY
    fred_snapshot = None
    if config.has_fred_key():
        dom_series = {
            "FED_RATES": "FEDFUNDS",
            "CPI_INFLATION": "CPIAUCSL",
            "PCE": "PCEPI",
            "GROWTH_JOBS": "UNRATE",
        }.get(detail.get("domain", ""))
        if dom_series:
            fred_snapshot = fetch_fred_latest(dom_series)

    return {
        "event": {
            "event_ticker": detail["event_ticker"],
            "series_ticker": detail["series_ticker"],
            "title": detail["title"],
            "sub_title": detail["sub_title"],
            "category": detail["category"],
            "ui_category": detail["ui_category"],
            "domain": detail["domain"],
            "overround_sum": detail["overround_sum"],
        },
        "selected_market": selected_eval,
        "outcomes": eval_outcomes,
        "orderbook": orderbook,
        "candlesticks": candlesticks,
        "news": enriched_news,
        "finbert_summary": {
            "raw_mean": pol["raw_finbert_mean"],
            "directional_shift": pol["directional_shift_score"],
            "hawkish_dovish_index": pol["hawkish_dovish_index"],
            "backend": pol["backend"],
            "status": finbert_engine.get_status(),
        },
        "fred_snapshot": fred_snapshot,
        "fx_usd_cad": round(fx_rate, 4),
    }


class PredictPaperBuyRequest(BaseModel):
    market_ticker: str
    side: str = Field(..., pattern="^(YES|NO|yes|no)$")
    stake_usd: float = Field(5.0, ge=1.0, le=500.0)
    ai_fair_prob: Optional[float] = None


@app.post("/api/predictions/paper-buy")
async def prediction_paper_buy(
    payload: PredictPaperBuyRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    return prediction_bot_engine.execute_paper_buy(
        user_id=prof.profile_id,
        market_ticker=payload.market_ticker,
        side=payload.side.upper(),
        stake_usd=payload.stake_usd,
        ai_fair_prob=payload.ai_fair_prob,
    )


class PredictPaperCloseRequest(BaseModel):
    position_id: int


@app.post("/api/predictions/paper-close")
async def prediction_paper_close(
    payload: PredictPaperCloseRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    return prediction_bot_engine.execute_paper_close(
        user_id=prof.profile_id,
        position_id=payload.position_id,
        exit_reason="EARLY_EXIT",
    )


class PredictAutoPilotRequest(BaseModel):
    enabled: bool
    max_stake_usd: Optional[float] = Field(None, ge=1.0, le=50.0)


@app.post("/api/predictions/auto-pilot")
async def prediction_toggle_auto_pilot(
    payload: PredictAutoPilotRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    updates: Dict[str, Any] = {"auto_pilot": 1 if payload.enabled else 0}
    if payload.max_stake_usd is not None:
        updates["max_stake_usd"] = float(payload.max_stake_usd)
    db_manager.update_prediction_account(prof.profile_id, **updates)
    return {"status": "SUCCESS", **updates}


class PredictResetRequest(BaseModel):
    starting_usd: float = Field(500.0, ge=50.0, le=10000.0)


@app.post("/api/predictions/reset-sandbox")
async def prediction_reset_sandbox(
    payload: PredictResetRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    db_manager.reset_prediction_account(prof.profile_id, starting_usd=payload.starting_usd)
    return {"status": "SUCCESS", "cash_usd": payload.starting_usd}


class RealPredictLogRequest(BaseModel):
    event_ticker: str = ""
    market_ticker: str
    event_title: str = ""
    outcome_label: str = ""
    side: str = Field(..., pattern="^(YES|NO|yes|no)$")
    entry_price_usd: float = Field(..., gt=0.0, lt=1.0)
    stake_usd: float = Field(..., ge=1.0)
    notes: str = ""


@app.post("/api/predictions/real-log")
async def prediction_real_log(
    payload: RealPredictLogRequest,
    prof: UserProfile = Depends(get_current_profile),
):
    macro_pulse = market_intel.get_macro_pulse(force_refresh=False)
    fx = float(getattr(macro_pulse, "usd_cad", 1.39) or 1.39)
    contracts = round(payload.stake_usd / payload.entry_price_usd, 4)
    tx_id = f"WSP_{prof.profile_id[:2].upper()}_{int(asyncio.get_running_loop().time() * 1000) % 1000000}"
    db_manager.save_real_predict_fill({
        "tx_id": tx_id,
        "profile_id": prof.profile_id,
        "event_ticker": payload.event_ticker,
        "market_ticker": payload.market_ticker,
        "event_title": payload.event_title or payload.market_ticker,
        "outcome_label": payload.outcome_label or payload.market_ticker,
        "side": payload.side.upper(),
        "status": "OPEN",
        "entry_price_usd": payload.entry_price_usd,
        "contracts": contracts,
        "stake_usd": round(payload.stake_usd, 2),
        "stake_cad": round(payload.stake_usd * fx, 2),
        "notes": payload.notes,
    })
    return {"status": "SUCCESS", "tx_id": tx_id, "contracts": contracts}


class RealPredictCloseRequest(BaseModel):
    tx_id: str
    exit_price_usd: float = Field(..., ge=0.0, le=1.0)


@app.post("/api/predictions/real-close")
async def prediction_real_close(payload: RealPredictCloseRequest):
    macro_pulse = market_intel.get_macro_pulse(force_refresh=False)
    fx = float(getattr(macro_pulse, "usd_cad", 1.39) or 1.39)
    db_manager.close_real_predict_fill(payload.tx_id, payload.exit_price_usd, fx_rate=fx)
    return {"status": "SUCCESS"}


@app.get("/api/predictions/portfolio")
async def get_prediction_portfolio(prof: UserProfile = Depends(get_current_profile)):
    return {
        **prediction_bot_engine.get_portfolio_summary(prof.profile_id),
        "leaderboard": prediction_bot_engine.get_predict_leaderboard(),
    }


@app.post("/api/predictions/run-cycle")
async def trigger_prediction_run_cycle(prof: UserProfile = Depends(get_current_profile)):
    summary = await asyncio.to_thread(prediction_bot_engine.run_prediction_cycle)
    return {
        "status": "SUCCESS",
        "cycle": summary,
        "portfolio": prediction_bot_engine.get_portfolio_summary(prof.profile_id),
        "leaderboard": prediction_bot_engine.get_predict_leaderboard(),
    }
