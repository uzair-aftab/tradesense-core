"""
TradeSense Persistent Database Engine
======================================
High-concurrency SQLite storage using Write-Ahead Logging (WAL) mode.
Guarantees permanent persistence of:
  1. Users & Authentication credentials
  2. Persistent Web Sessions (F5 refresh immunity)
  3. User Paper Portfolios, Cash, & Active Positions
  4. Real-World Wealthsimple Copier Trades (with linked transaction IDs)
  5. User Settings & Risk Parameters
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger("hfp.database")

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "tradesense.db"


class DatabaseManager:
    """Centralized, thread-safe database interface."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager yielding a thread-safe connection with Row factory."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create all tables and indices if they do not exist."""
        with self.get_connection() as conn:
            conn.executescript(
                """
                -- Users
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    cash_balance REAL DEFAULT 10000.0,
                    starting_capital REAL DEFAULT 10000.0,
                    risk_per_trade REAL DEFAULT 0.02,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP
                );

                -- Persistent Web Sessions (F5 Refresh Immunity)
                CREATE TABLE IF NOT EXISTS user_sessions (
                    session_token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                -- Paper Trading Active Positions
                CREATE TABLE IF NOT EXISTS user_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    ticker TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    avg_cost REAL NOT NULL,
                    current_price REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    trailing_stop_pct REAL,
                    trailing_stop_peak REAL,
                    opened_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    UNIQUE(user_id, ticker)
                );

                -- Paper Trading Fills Ledger
                CREATE TABLE IF NOT EXISTS user_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    order_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    total_cost REAL NOT NULL,
                    pnl REAL DEFAULT 0.0,
                    exit_reason TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                -- Wealthsimple Mobile Copier Lifecycle Table
                CREATE TABLE IF NOT EXISTS wealthsimple_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tx_id TEXT UNIQUE NOT NULL,
                    user_id INTEGER NOT NULL,
                    ticker TEXT NOT NULL,
                    ws_symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    status TEXT NOT NULL, -- 'OPEN', 'CLOSED', 'DISMISSED'
                    suggested_entry REAL NOT NULL,
                    actual_entry REAL,
                    quantity REAL NOT NULL,
                    capital_cad REAL NOT NULL,
                    target_price REAL,
                    stop_price REAL,
                    suggested_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    executed_time TIMESTAMP,
                    exit_price REAL,
                    actual_exit REAL,
                    exit_time TIMESTAMP,
                    realized_pnl_cad REAL DEFAULT 0.0,
                    realized_pnl_pct REAL DEFAULT 0.0,
                    closing_reason TEXT,
                    notes TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                -- User Application Settings
                CREATE TABLE IF NOT EXISTS user_settings (
                    user_id INTEGER PRIMARY KEY,
                    active_ticker TEXT DEFAULT 'BTC-USD',
                    active_strategy TEXT DEFAULT 'Ensemble Multi-Strategy Alpha',
                    timeframe TEXT DEFAULT '1d',
                    lookback TEXT DEFAULT '6mo',
                    sound_alerts_enabled INTEGER DEFAULT 1,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                                -- TradeSense v5 Persistent Virtual Bot Tables
                CREATE TABLE IF NOT EXISTS virtual_bot_accounts (
                    user_id TEXT PRIMARY KEY,
                    starting_virtual_cad REAL DEFAULT 10000.0,
                    virtual_cash_cad REAL DEFAULT 10000.0,
                    is_armed INTEGER DEFAULT 1,
                    ws_tier TEXT DEFAULT 'Core',
                    usd_account_active INTEGER DEFAULT 0,
                    risk_per_trade REAL DEFAULT 0.02,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS virtual_bot_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    ws_symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    current_price REAL NOT NULL,
                    predicted_p50 REAL NOT NULL,
                    target_p90 REAL NOT NULL,
                    stop_p10 REAL NOT NULL,
                    bars_held INTEGER DEFAULT 0,
                    horizon_bars INTEGER DEFAULT 5,
                    entry_fee_cad REAL DEFAULT 0.0,
                    dna_profile TEXT,
                    opened_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(user_id, ticker)
                );

                CREATE TABLE IF NOT EXISTS virtual_bot_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    ws_symbol TEXT NOT NULL,
                    mode TEXT DEFAULT 'LIVE_VIRTUAL',
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    predicted_p50 REAL NOT NULL,
                    quantity REAL NOT NULL,
                    gross_pnl_cad REAL NOT NULL,
                    ws_fees_cad REAL NOT NULL,
                    net_pnl_cad REAL NOT NULL,
                    net_pnl_pct REAL NOT NULL,
                    prediction_hit INTEGER DEFAULT 0,
                    exit_reason TEXT,
                    opened_at TEXT,
                    closed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_vbot_pos_user ON virtual_bot_positions(user_id);
                CREATE INDEX IF NOT EXISTS idx_vbot_trades_user ON virtual_bot_trades(user_id, closed_at);

                -- TradeSense v6 Passwordless Profiles & Real Wealthsimple Positions
                CREATE TABLE IF NOT EXISTS user_profiles (
                    profile_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    avatar_initials TEXT NOT NULL,
                    accent_color TEXT DEFAULT '#38bdf8',
                    ws_tier TEXT DEFAULT 'Core',
                    usd_account_active INTEGER DEFAULT 0,
                    active_symbol TEXT DEFAULT 'BTC-USD',
                    active_timeframe TEXT DEFAULT '1h',
                    horizon_bars INTEGER DEFAULT 5,
                    model_preset TEXT DEFAULT 'AUTO_DNA',
                    selected_models_json TEXT DEFAULT '[]',
                    blending_mode TEXT DEFAULT 'WALK_FORWARD',
                    use_proxy_route INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_active_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS real_ws_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tx_id TEXT UNIQUE NOT NULL,
                    profile_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    ws_symbol TEXT NOT NULL,
                    route_type TEXT DEFAULT 'DIRECT',
                    status TEXT DEFAULT 'OPEN',
                    entry_price REAL NOT NULL,
                    current_price REAL NOT NULL,
                    quantity REAL NOT NULL,
                    capital_cad REAL NOT NULL,
                    target_price REAL NOT NULL,
                    stop_price REAL NOT NULL,
                    trailing_stop_price REAL,
                    est_fee_cad REAL DEFAULT 0.0,
                    exit_price REAL,
                    realized_pnl_cad REAL DEFAULT 0.0,
                    realized_pnl_pct REAL DEFAULT 0.0,
                    exit_reason TEXT,
                    opened_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    closed_at TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_user_profiles_active ON user_profiles(last_active_at);
                CREATE INDEX IF NOT EXISTS idx_real_ws_profile_status ON real_ws_positions(profile_id, status);

                -- Indices
                CREATE INDEX IF NOT EXISTS idx_sessions_token ON user_sessions(session_token);
                CREATE INDEX IF NOT EXISTS idx_ws_trades_user_status ON wealthsimple_trades(user_id, status);
                CREATE INDEX IF NOT EXISTS idx_user_positions_lookup ON user_positions(user_id, ticker);

                -- TradeSense v8 Wealthsimple Predict (Kalshi) Sandbox & Audit Tables
                CREATE TABLE IF NOT EXISTS prediction_paper_accounts (
                    user_id TEXT PRIMARY KEY,
                    starting_usd REAL DEFAULT 500.0,
                    cash_usd REAL DEFAULT 500.0,
                    auto_pilot INTEGER DEFAULT 1,
                    max_stake_usd REAL DEFAULT 5.0,
                    max_open_events INTEGER DEFAULT 5,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS prediction_paper_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    event_ticker TEXT NOT NULL,
                    market_ticker TEXT NOT NULL,
                    series_ticker TEXT NOT NULL,
                    event_title TEXT NOT NULL,
                    outcome_label TEXT NOT NULL,
                    side TEXT NOT NULL,
                    contracts REAL NOT NULL,
                    entry_price_usd REAL NOT NULL,
                    current_price_usd REAL NOT NULL,
                    entry_fee_usd REAL DEFAULT 0.0,
                    stake_usd REAL NOT NULL,
                    stake_cad REAL NOT NULL,
                    fx_rate REAL DEFAULT 1.39,
                    ai_fair_prob REAL NOT NULL,
                    market_prob_entry REAL NOT NULL,
                    close_time TEXT,
                    opened_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS prediction_paper_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    event_ticker TEXT NOT NULL,
                    market_ticker TEXT NOT NULL,
                    event_title TEXT NOT NULL,
                    outcome_label TEXT NOT NULL,
                    side TEXT NOT NULL,
                    contracts REAL NOT NULL,
                    entry_price_usd REAL NOT NULL,
                    exit_price_usd REAL NOT NULL,
                    stake_usd REAL NOT NULL,
                    gross_pnl_usd REAL NOT NULL,
                    fees_usd REAL NOT NULL,
                    net_pnl_usd REAL NOT NULL,
                    net_pnl_cad REAL NOT NULL,
                    roi_pct REAL NOT NULL,
                    ai_fair_prob REAL NOT NULL,
                    market_prob_entry REAL NOT NULL,
                    outcome_won INTEGER DEFAULT 0,
                    brier_ai REAL,
                    brier_market REAL,
                    exit_reason TEXT NOT NULL,
                    opened_at TEXT,
                    closed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS real_ws_predict_fills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tx_id TEXT UNIQUE NOT NULL,
                    profile_id TEXT NOT NULL,
                    event_ticker TEXT NOT NULL,
                    market_ticker TEXT NOT NULL,
                    event_title TEXT NOT NULL,
                    outcome_label TEXT NOT NULL,
                    side TEXT NOT NULL,
                    status TEXT DEFAULT 'OPEN',
                    entry_price_usd REAL NOT NULL,
                    contracts REAL NOT NULL,
                    stake_usd REAL NOT NULL,
                    stake_cad REAL NOT NULL,
                    exit_price_usd REAL,
                    realized_pnl_usd REAL DEFAULT 0.0,
                    realized_pnl_cad REAL DEFAULT 0.0,
                    notes TEXT,
                    opened_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    closed_at TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_pred_pos_user ON prediction_paper_positions(user_id);
                CREATE INDEX IF NOT EXISTS idx_pred_trades_user ON prediction_paper_trades(user_id, closed_at);
                CREATE INDEX IF NOT EXISTS idx_real_pred_profile ON real_ws_predict_fills(profile_id, status);
                """
            )
        with self.get_connection() as conn:
            try:
                conn.execute("ALTER TABLE user_profiles ADD COLUMN use_proxy_route INTEGER DEFAULT 1;")
            except Exception:
                pass
            v9_pos_cols = [
                ("tp1_price", "REAL"),
                ("tp2_price", "REAL"),
                ("tp1_hit", "INTEGER DEFAULT 0"),
                ("active_stop_price", "REAL"),
                ("peak_price", "REAL"),
                ("trailing_stage", "TEXT DEFAULT 'INITIAL'"),
                ("trailing_mode", "TEXT DEFAULT 'SINGLE_LOT_TRAIL'"),
                ("timeframe", "TEXT DEFAULT '1d'"),
                ("max_hold_bars", "INTEGER DEFAULT 20"),
                ("realized_partial_usd", "REAL DEFAULT 0.0"),
                ("atr_entry", "REAL DEFAULT 0.0"),
            ]
            existing_pos = {r["name"] for r in conn.execute("PRAGMA table_info(virtual_bot_positions)").fetchall()}
            for col_name, col_type in v9_pos_cols:
                if col_name not in existing_pos:
                    conn.execute(f"ALTER TABLE virtual_bot_positions ADD COLUMN {col_name} {col_type};")

            v9_trade_cols = [
                ("side", "TEXT DEFAULT 'BUY'"),
                ("trailing_stage", "TEXT DEFAULT 'INITIAL'"),
            ]
            existing_trd = {r["name"] for r in conn.execute("PRAGMA table_info(virtual_bot_trades)").fetchall()}
            for col_name, col_type in v9_trade_cols:
                if col_name not in existing_trd:
                    conn.execute(f"ALTER TABLE virtual_bot_trades ADD COLUMN {col_name} {col_type};")

            existing_acc = {r["name"] for r in conn.execute("PRAGMA table_info(virtual_bot_accounts)").fetchall()}
            if "trailing_mode" not in existing_acc:
                conn.execute("ALTER TABLE virtual_bot_accounts ADD COLUMN trailing_mode TEXT DEFAULT 'SINGLE_LOT_TRAIL';")
        logger.info("Database initialized successfully at %s", self.db_path)

    # ══════════════════════════════════════════════════════════════════════
    #  User Management
    # ══════════════════════════════════════════════════════════════════════

    def create_user(
        self,
        username: str,
        password_hash: str,
        salt: str,
        starting_capital: float = 10000.0,
    ) -> int:
        """Create new user with isolated default portfolio and settings."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (username, password_hash, salt, cash_balance, starting_capital)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username.strip(), password_hash, salt, starting_capital, starting_capital),
            )
            user_id = cursor.lastrowid
            # Default settings
            conn.execute(
                """
                INSERT INTO user_settings (user_id, active_ticker, active_strategy)
                VALUES (?, 'BTC-USD', 'Ensemble Multi-Strategy Alpha')
                """,
                (user_id,),
            )
            return user_id

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        """Lookup user by username."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? COLLATE NOCASE",
                (username.strip(),),
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Lookup user by ID."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def update_user_last_login(self, user_id: int) -> None:
        """Update last login timestamp."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?",
                (user_id,),
            )

    def update_user_balance(self, user_id: int, cash_balance: float) -> None:
        """Update persistent cash balance for user."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE users SET cash_balance = ? WHERE id = ?",
                (round(cash_balance, 2), user_id),
            )

    def reset_user_account(self, user_id: int) -> None:
        """Reset user account cash to starting capital and wipe positions/trades."""
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE users SET cash_balance = starting_capital WHERE id = ?
                """,
                (user_id,),
            )
            conn.execute("DELETE FROM user_positions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM user_trades WHERE user_id = ?", (user_id,))

    # ══════════════════════════════════════════════════════════════════════
    #  Session Management (F5 Refresh Immunity)
    # ══════════════════════════════════════════════════════════════════════

    def create_session(self, user_id: int, session_token: str, expires_at: datetime) -> None:
        """Insert or replace active user session."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO user_sessions (session_token, user_id, expires_at)
                VALUES (?, ?, ?)
                """,
                (session_token, user_id, expires_at.isoformat()),
            )

    def get_session(self, session_token: str) -> Optional[Dict[str, Any]]:
        """Verify session token and return user row if valid."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT s.session_token, s.expires_at, u.*
                FROM user_sessions s
                JOIN users u ON s.user_id = u.id
                WHERE s.session_token = ?
                """,
                (session_token,),
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            expires = datetime.fromisoformat(data["expires_at"])
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires:
                # Expired
                self.delete_session(session_token)
                return None
            return data

    def delete_session(self, session_token: str) -> None:
        """Delete user session on logout."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM user_sessions WHERE session_token = ?", (session_token,))

    # ══════════════════════════════════════════════════════════════════════
    #  Paper Positions & Trades Persistence
    # ══════════════════════════════════════════════════════════════════════

    def get_user_positions(self, user_id: int) -> Dict[str, Dict[str, Any]]:
        """Retrieve all active paper positions for user."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM user_positions WHERE user_id = ?",
                (user_id,),
            ).fetchall()
            return {r["ticker"]: dict(r) for r in rows}

    def save_user_position(
        self,
        user_id: int,
        ticker: str,
        quantity: float,
        avg_cost: float,
        current_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        trailing_stop_pct: Optional[float] = None,
        trailing_stop_peak: Optional[float] = None,
    ) -> None:
        """Insert or update user's active paper position."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO user_positions (
                    user_id, ticker, quantity, avg_cost, current_price,
                    stop_loss, take_profit, trailing_stop_pct, trailing_stop_peak, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id, ticker) DO UPDATE SET
                    quantity = excluded.quantity,
                    avg_cost = excluded.avg_cost,
                    current_price = excluded.current_price,
                    stop_loss = excluded.stop_loss,
                    take_profit = excluded.take_profit,
                    trailing_stop_pct = excluded.trailing_stop_pct,
                    trailing_stop_peak = excluded.trailing_stop_peak,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    user_id,
                    ticker,
                    quantity,
                    avg_cost,
                    current_price,
                    stop_loss,
                    take_profit,
                    trailing_stop_pct,
                    trailing_stop_peak,
                ),
            )

    def delete_user_position(self, user_id: int, ticker: str) -> None:
        """Delete closed position."""
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM user_positions WHERE user_id = ? AND ticker = ?",
                (user_id, ticker),
            )

    def record_user_trade(
        self,
        user_id: int,
        order_id: str,
        ticker: str,
        side: str,
        quantity: float,
        fill_price: float,
        total_cost: float,
        pnl: float = 0.0,
        exit_reason: Optional[str] = None,
    ) -> int:
        """Record paper trade fill."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO user_trades (
                    user_id, order_id, ticker, side, quantity, fill_price, total_cost, pnl, exit_reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    order_id,
                    ticker,
                    side,
                    quantity,
                    fill_price,
                    total_cost,
                    pnl,
                    exit_reason,
                ),
            )
            return cursor.lastrowid

    def get_user_trades(self, user_id: int, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent paper trade fills."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM user_trades WHERE user_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ══════════════════════════════════════════════════════════════════════
    #  Wealthsimple Mobile Copier Lifecycle Methods
    # ══════════════════════════════════════════════════════════════════════

    def get_today_ws_trade_count(self, user_id: int) -> int:
        """Get total trades created today for sequential ID numbering."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.get_connection() as conn:
            val = conn.execute(
                """
                SELECT COUNT(*) FROM wealthsimple_trades
                WHERE user_id = ? AND DATE(suggested_time) = DATE(?)
                """,
                (user_id, today),
            ).fetchone()[0]
            return int(val)

    def create_ws_trade(
        self,
        tx_id: str,
        user_id: int,
        ticker: str,
        ws_symbol: str,
        side: str,
        status: str,
        suggested_entry: float,
        actual_entry: float,
        quantity: float,
        capital_cad: float,
        target_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        notes: Optional[str] = None,
    ) -> int:
        """Insert new Wealthsimple trade."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO wealthsimple_trades (
                    tx_id, user_id, ticker, ws_symbol, side, status,
                    suggested_entry, actual_entry, quantity, capital_cad,
                    target_price, stop_price, executed_time, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?)
                """,
                (
                    tx_id,
                    user_id,
                    ticker,
                    ws_symbol,
                    side,
                    status,
                    suggested_entry,
                    actual_entry,
                    quantity,
                    capital_cad,
                    target_price,
                    stop_price,
                    notes,
                ),
            )
            return cursor.lastrowid

    def get_active_ws_trades(self, user_id: int) -> List[Dict[str, Any]]:
        """Get all open Wealthsimple trades for user."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM wealthsimple_trades
                WHERE user_id = ? AND status = 'OPEN'
                ORDER BY executed_time DESC
                """,
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_closed_ws_trades(self, user_id: int, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all closed Wealthsimple trades for user."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM wealthsimple_trades
                WHERE user_id = ? AND status = 'CLOSED'
                ORDER BY exit_time DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_ws_trade_by_tx_id(self, tx_id: str) -> Optional[Dict[str, Any]]:
        """Lookup Wealthsimple trade by transaction ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM wealthsimple_trades WHERE tx_id = ?",
                (tx_id,),
            ).fetchone()
            return dict(row) if row else None

    def close_ws_trade(
        self,
        tx_id: str,
        actual_exit_price: float,
        realized_pnl_cad: float,
        realized_pnl_pct: float,
        closing_reason: str,
    ) -> None:
        """Mark Wealthsimple trade as closed and record final PnL."""
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE wealthsimple_trades SET
                    status = 'CLOSED',
                    actual_exit = ?,
                    exit_price = ?,
                    exit_time = CURRENT_TIMESTAMP,
                    realized_pnl_cad = ?,
                    realized_pnl_pct = ?,
                    closing_reason = ?
                WHERE tx_id = ?
                """,
                (
                    actual_exit_price,
                    actual_exit_price,
                    realized_pnl_cad,
                    realized_pnl_pct,
                    closing_reason,
                    tx_id,
                ),
            )

    # ══════════════════════════════════════════════════════════════════════
    #  Settings Persistence
    # ══════════════════════════════════════════════════════════════════════

    def get_user_settings(self, user_id: int) -> Dict[str, Any]:
        """Fetch user settings."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM user_settings WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row:
                return dict(row)
            return {
                "active_ticker": "BTC-USD",
                "active_strategy": "Ensemble Multi-Strategy Alpha",
                "timeframe": "1d",
                "lookback": "6mo",
                "sound_alerts_enabled": 1,
            }

    def save_user_settings(
        self,
        user_id: int,
        active_ticker: Optional[str] = None,
        active_strategy: Optional[str] = None,
        timeframe: Optional[str] = None,
        lookback: Optional[str] = None,
        sound_alerts_enabled: Optional[int] = None,
    ) -> None:
        """Save user settings."""
        current = self.get_user_settings(user_id)
        ticker = active_ticker or current.get("active_ticker", "BTC-USD")
        strat = active_strategy or current.get("active_strategy", "Ensemble Multi-Strategy Alpha")
        tf = timeframe or current.get("timeframe", "1d")
        lb = lookback or current.get("lookback", "6mo")
        sound = sound_alerts_enabled if sound_alerts_enabled is not None else current.get("sound_alerts_enabled", 1)

        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO user_settings (user_id, active_ticker, active_strategy, timeframe, lookback, sound_alerts_enabled)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    active_ticker = excluded.active_ticker,
                    active_strategy = excluded.active_strategy,
                    timeframe = excluded.timeframe,
                    lookback = excluded.lookback,
                    sound_alerts_enabled = excluded.sound_alerts_enabled
                """,
                (user_id, ticker, strat, tf, lb, sound),
            )



    # ======================================================================
    #  TradeSense v5 Virtual-Money Bot Engine Persistence
    # ======================================================================

    def get_or_create_virtual_account(
        self,
        user_id: str = "apex_quant",
        starting_cash: float = 10000.0,
        ws_tier: str = "Core",
        usd_account_active: bool = False,
    ) -> Dict[str, Any]:
        """Fetch or initialize the user's persistent virtual trading account."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM virtual_bot_accounts WHERE user_id = ?",
                (str(user_id),),
            ).fetchone()
            if row:
                d = dict(row)
                if not d.get("trailing_mode"):
                    d["trailing_mode"] = "SINGLE_LOT_TRAIL"
                return d

            conn.execute(
                """
                INSERT INTO virtual_bot_accounts (user_id, starting_virtual_cad, virtual_cash_cad, is_armed, ws_tier, usd_account_active, trailing_mode)
                VALUES (?, ?, ?, 1, ?, ?, 'SINGLE_LOT_TRAIL')
                """,
                (str(user_id), starting_cash, starting_cash, ws_tier, 1 if usd_account_active else 0),
            )
            return {
                "user_id": str(user_id),
                "starting_virtual_cad": starting_cash,
                "virtual_cash_cad": starting_cash,
                "is_armed": 1,
                "ws_tier": ws_tier,
                "usd_account_active": 1 if usd_account_active else 0,
                "risk_per_trade": 0.02,
                "trailing_mode": "SINGLE_LOT_TRAIL",
            }

    def update_virtual_account(
        self,
        user_id: str,
        virtual_cash_cad: Optional[float] = None,
        is_armed: Optional[bool] = None,
        ws_tier: Optional[str] = None,
        usd_account_active: Optional[bool] = None,
        trailing_mode: Optional[str] = None,
    ) -> None:
        """Update virtual account balance, armed status, trailing mode, or fee tier."""
        curr = self.get_or_create_virtual_account(user_id)
        cash = virtual_cash_cad if virtual_cash_cad is not None else curr["virtual_cash_cad"]
        armed = (1 if is_armed else 0) if is_armed is not None else curr["is_armed"]
        tier = ws_tier if ws_tier is not None else curr["ws_tier"]
        usd_acc = (1 if usd_account_active else 0) if usd_account_active is not None else curr["usd_account_active"]
        t_mode = trailing_mode if trailing_mode in ("SINGLE_LOT_TRAIL", "HYBRID_SCALE_OUT") else curr.get("trailing_mode", "SINGLE_LOT_TRAIL")

        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE virtual_bot_accounts
                SET virtual_cash_cad = ?, is_armed = ?, ws_tier = ?, usd_account_active = ?, trailing_mode = ?, updated_at = CURRENT_TIMESTAMP
                WHERE user_id = ?
                """,
                (cash, armed, tier, usd_acc, t_mode, str(user_id)),
            )

    def reset_virtual_wallet(
        self,
        user_id: str,
        starting_cash: float = 10000.0,
        clear_history: bool = True,
    ) -> None:
        """Reset virtual wallet to starting cash and wipe open positions (and optional trade history)."""
        self.get_or_create_virtual_account(user_id, starting_cash=starting_cash)
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE virtual_bot_accounts
                SET starting_virtual_cad = ?, virtual_cash_cad = ?, updated_at = CURRENT_TIMESTAMP
                WHERE user_id = ?
                """,
                (starting_cash, starting_cash, str(user_id)),
            )
            conn.execute("DELETE FROM virtual_bot_positions WHERE user_id = ?", (str(user_id),))
            if clear_history:
                conn.execute("DELETE FROM virtual_bot_trades WHERE user_id = ?", (str(user_id),))

    reset_virtual_portfolio = reset_virtual_wallet

    def get_virtual_positions(self, user_id: str) -> List[Dict[str, Any]]:
        """Retrieve all active open virtual positions."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM virtual_bot_positions WHERE user_id = ? ORDER BY opened_at DESC",
                (str(user_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_virtual_position(
        self,
        user_id: str,
        ticker: str,
        ws_symbol: str,
        side: str,
        quantity: float,
        entry_price: float,
        current_price: float,
        predicted_p50: float,
        target_p90: float,
        stop_p10: float,
        entry_fee_cad: float,
        dna_profile: str,
        horizon_bars: int = 5,
        *,
        tp1_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
        active_stop_price: Optional[float] = None,
        peak_price: Optional[float] = None,
        trailing_stage: str = "INITIAL",
        trailing_mode: str = "SINGLE_LOT_TRAIL",
        timeframe: str = "1d",
        max_hold_bars: int = 20,
        atr_entry: float = 0.0,
    ) -> None:
        """Insert or update an active virtual position with monotonic trailing state."""
        tp1_v = float(tp1_price) if tp1_price is not None else float(predicted_p50 if predicted_p50 > entry_price else target_p90)
        tp2_v = float(tp2_price) if tp2_price is not None else float(target_p90)
        act_stop = float(active_stop_price) if active_stop_price is not None else float(stop_p10)
        peak_v = float(peak_price) if peak_price is not None else float(max(entry_price, current_price))
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO virtual_bot_positions (
                    user_id, ticker, ws_symbol, side, quantity, entry_price, current_price,
                    predicted_p50, target_p90, stop_p10, entry_fee_cad, dna_profile, horizon_bars,
                    tp1_price, tp2_price, tp1_hit, active_stop_price, peak_price,
                    trailing_stage, trailing_mode, timeframe, max_hold_bars, realized_partial_usd, atr_entry
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, 0.0, ?)
                ON CONFLICT(user_id, ticker) DO UPDATE SET
                    current_price = excluded.current_price,
                    predicted_p50 = excluded.predicted_p50,
                    target_p90 = excluded.target_p90,
                    stop_p10 = excluded.stop_p10,
                    tp1_price = excluded.tp1_price,
                    tp2_price = excluded.tp2_price,
                    active_stop_price = excluded.active_stop_price,
                    peak_price = excluded.peak_price,
                    trailing_stage = excluded.trailing_stage,
                    trailing_mode = excluded.trailing_mode,
                    timeframe = excluded.timeframe,
                    max_hold_bars = excluded.max_hold_bars,
                    atr_entry = excluded.atr_entry,
                    bars_held = bars_held + 1
                """,
                (
                    str(user_id), ticker, ws_symbol, side, quantity, entry_price, current_price,
                    predicted_p50, target_p90, stop_p10, entry_fee_cad, dna_profile, horizon_bars,
                    tp1_v, tp2_v, act_stop, peak_v, trailing_stage, trailing_mode, timeframe, max_hold_bars, atr_entry,
                ),
            )

    def update_virtual_position_price(self, user_id: str, ticker: str, current_price: float) -> None:
        """Update mark-to-market price on an open virtual swing position."""
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE virtual_bot_positions SET current_price = ? WHERE user_id = ? AND ticker = ?",
                (float(current_price), str(user_id), ticker),
            )

    def update_virtual_position_trailing(
        self,
        user_id: str,
        ticker: str,
        current_price: float,
        active_stop_price: float,
        peak_price: float,
        trailing_stage: str,
        tp1_hit: bool,
        quantity: Optional[float] = None,
        realized_partial_usd: Optional[float] = None,
        increment_bars: bool = False,
    ) -> None:
        """Persist monotonic trailing stop, peak watermark, and partial TP1 state."""
        sets = [
            "current_price = ?",
            "active_stop_price = ?",
            "peak_price = ?",
            "trailing_stage = ?",
            "tp1_hit = ?",
        ]
        params: List[Any] = [
            float(current_price),
            float(active_stop_price),
            float(peak_price),
            str(trailing_stage),
            1 if tp1_hit else 0,
        ]
        if quantity is not None:
            sets.append("quantity = ?")
            params.append(float(quantity))
        if realized_partial_usd is not None:
            sets.append("realized_partial_usd = COALESCE(realized_partial_usd, 0.0) + ?")
            params.append(float(realized_partial_usd))
        if increment_bars:
            sets.append("bars_held = COALESCE(bars_held, 0) + 1")
        params.extend([str(user_id), ticker])
        with self.get_connection() as conn:
            conn.execute(
                f"UPDATE virtual_bot_positions SET {', '.join(sets)} WHERE user_id = ? AND ticker = ?",
                tuple(params),
            )

    def delete_virtual_position(self, user_id: str, ticker: str) -> None:
        """Remove a closed position from active positions."""
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM virtual_bot_positions WHERE user_id = ? AND ticker = ?",
                (str(user_id), ticker),
            )

    def record_virtual_trade(
        self,
        user_id: str,
        ticker: str,
        ws_symbol: str,
        entry_price: float,
        exit_price: float,
        predicted_p50: float,
        quantity: float,
        gross_pnl_cad: float,
        ws_fees_cad: float,
        net_pnl_cad: float,
        net_pnl_pct: float,
        prediction_hit: bool,
        exit_reason: str,
        mode: str = "LIVE_VIRTUAL",
        opened_at: Optional[str] = None,
        side: str = "BUY",
        trailing_stage: str = "INITIAL",
    ) -> None:
        """Record a completed virtual trade into the proof-of-edge ledger."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO virtual_bot_trades (
                    user_id, ticker, ws_symbol, mode, entry_price, exit_price,
                    predicted_p50, quantity, gross_pnl_cad, ws_fees_cad,
                    net_pnl_cad, net_pnl_pct, prediction_hit, exit_reason, opened_at, side, trailing_stage
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(user_id), ticker, ws_symbol, mode, entry_price, exit_price,
                    predicted_p50, quantity, gross_pnl_cad, ws_fees_cad,
                    net_pnl_cad, net_pnl_pct, 1 if prediction_hit else 0, exit_reason,
                    opened_at, side, trailing_stage,
                ),
            )

    def save_virtual_trade(self, trade_data_or_user_id, *args, **kwargs) -> None:
        """Compatibility wrapper accepting dict or kwargs."""
        if isinstance(trade_data_or_user_id, dict):
            d = trade_data_or_user_id
            self.record_virtual_trade(
                user_id=d.get("user_id"),
                ticker=d.get("ticker"),
                ws_symbol=d.get("ws_symbol", d.get("ticker")),
                entry_price=float(d.get("entry_price", 0.0)),
                exit_price=float(d.get("exit_price", 0.0)),
                predicted_p50=float(d.get("predicted_p50", 0.0)),
                quantity=float(d.get("quantity", 0.0)),
                gross_pnl_cad=float(d.get("gross_pnl_cad", 0.0)),
                ws_fees_cad=float(d.get("ws_fees_cad", 0.0)),
                net_pnl_cad=float(d.get("net_pnl_cad", 0.0)),
                net_pnl_pct=float(d.get("net_pnl_pct", 0.0)),
                prediction_hit=bool(d.get("prediction_hit", False)),
                exit_reason=str(d.get("exit_reason", "")),
                mode=str(d.get("mode", "LIVE_VIRTUAL")),
                opened_at=d.get("opened_at"),
                side=str(d.get("side", "BUY")),
                trailing_stage=str(d.get("trailing_stage", "INITIAL")),
            )
        else:
            self.record_virtual_trade(trade_data_or_user_id, *args, **kwargs)

    get_virtual_trade_history = lambda self, user_id, limit=100: self.get_virtual_trades(user_id, limit)

    def get_virtual_trades(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve historical virtual trades."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM virtual_bot_trades
                WHERE user_id = ?
                ORDER BY closed_at DESC
                LIMIT ?
                """,
                (str(user_id), limit),
            ).fetchall()
            return [dict(r) for r in rows]



    # ======================================================================
    #  TradeSense v6 Multi-Profile & Real Wealthsimple Trade Engine
    # ======================================================================

    def get_user_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve profile attributes by slug (e.g. 'uzair', 'waleed')."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE profile_id = ?",
                (str(profile_id).lower(),),
            ).fetchone()
            return dict(row) if row else None

    def list_user_profiles(self) -> List[Dict[str, Any]]:
        """List all registered user profiles ordered by creation time."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM user_profiles ORDER BY created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def save_user_profile(self, data: Dict[str, Any]) -> None:
        """Create or update a user profile."""
        pid = str(data["profile_id"]).lower()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO user_profiles (
                    profile_id, display_name, avatar_initials, accent_color,
                    ws_tier, usd_account_active, active_symbol, active_timeframe,
                    horizon_bars, model_preset, selected_models_json, blending_mode,
                    use_proxy_route, last_active_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(profile_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    avatar_initials = excluded.avatar_initials,
                    accent_color = excluded.accent_color,
                    ws_tier = excluded.ws_tier,
                    usd_account_active = excluded.usd_account_active,
                    active_symbol = excluded.active_symbol,
                    active_timeframe = excluded.active_timeframe,
                    horizon_bars = excluded.horizon_bars,
                    model_preset = excluded.model_preset,
                    selected_models_json = excluded.selected_models_json,
                    blending_mode = excluded.blending_mode,
                    use_proxy_route = excluded.use_proxy_route,
                    last_active_at = CURRENT_TIMESTAMP
                """,
                (
                    pid,
                    data.get("display_name", pid.capitalize()),
                    data.get("avatar_initials", pid[:2].upper()),
                    data.get("accent_color", "#38bdf8"),
                    data.get("ws_tier", "Core"),
                    1 if data.get("usd_account_active") else 0,
                    data.get("active_symbol", "BTC-USD"),
                    data.get("active_timeframe", "1h"),
                    int(data.get("horizon_bars", 5)),
                    data.get("model_preset", "AUTO_DNA"),
                    data.get("selected_models_json", "[]"),
                    data.get("blending_mode", "WALK_FORWARD"),
                    1 if data.get("use_proxy_route", 0) else 0,
                ),
            )

    def delete_user_profile(self, profile_id: str) -> None:
        """Delete a profile and associated accounts."""
        pid = str(profile_id).lower()
        with self.get_connection() as conn:
            conn.execute("DELETE FROM user_profiles WHERE profile_id = ?", (pid,))
            conn.execute("DELETE FROM virtual_bot_accounts WHERE user_id = ?", (pid,))
            conn.execute("DELETE FROM virtual_bot_positions WHERE user_id = ?", (pid,))
            conn.execute("DELETE FROM virtual_bot_trades WHERE user_id = ?", (pid,))
            conn.execute("DELETE FROM real_ws_positions WHERE profile_id = ?", (pid,))
            conn.execute("DELETE FROM prediction_paper_accounts WHERE user_id = ?", (pid,))
            conn.execute("DELETE FROM prediction_paper_positions WHERE user_id = ?", (pid,))
            conn.execute("DELETE FROM prediction_paper_trades WHERE user_id = ?", (pid,))
            conn.execute("DELETE FROM real_ws_predict_fills WHERE profile_id = ?", (pid,))

    def get_real_ws_positions(self, profile_id: Optional[str] = None, status: str = "OPEN") -> List[Dict[str, Any]]:
        """Retrieve real logged Wealthsimple positions (OPEN or CLOSED)."""
        with self.get_connection() as conn:
            if profile_id:
                rows = conn.execute(
                    "SELECT * FROM real_ws_positions WHERE profile_id = ? AND status = ? ORDER BY opened_at DESC",
                    (str(profile_id).lower(), status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM real_ws_positions WHERE status = ? ORDER BY opened_at DESC",
                    (status,),
                ).fetchall()
            return [dict(r) for r in rows]

    def save_real_ws_position(self, data: Dict[str, Any]) -> None:
        """Log a real Wealthsimple execution fill."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO real_ws_positions (
                    tx_id, profile_id, ticker, ws_symbol, route_type, status,
                    entry_price, current_price, quantity, capital_cad,
                    target_price, stop_price, trailing_stop_price, est_fee_cad
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tx_id) DO UPDATE SET
                    current_price = excluded.current_price,
                    trailing_stop_price = excluded.trailing_stop_price
                """,
                (
                    data["tx_id"],
                    str(data["profile_id"]).lower(),
                    data["ticker"],
                    data["ws_symbol"],
                    data.get("route_type", "DIRECT"),
                    data.get("status", "OPEN"),
                    float(data["entry_price"]),
                    float(data.get("current_price", data["entry_price"])),
                    float(data["quantity"]),
                    float(data["capital_cad"]),
                    float(data["target_price"]),
                    float(data["stop_price"]),
                    float(data.get("trailing_stop_price", data["stop_price"])),
                    float(data.get("est_fee_cad", 0.0)),
                ),
            )

    def close_real_ws_position(
        self,
        tx_id: str,
        exit_price: float,
        exit_reason: str = "MANUAL_CLOSE",
        realized_pnl_cad: Optional[float] = None,
        realized_pnl_pct: Optional[float] = None,
    ) -> None:
        """Close a real Wealthsimple position and record realized CAD outcome."""
        with self.get_connection() as conn:
            if realized_pnl_cad is None or realized_pnl_pct is None:
                row = conn.execute("SELECT entry_price, quantity FROM real_ws_positions WHERE tx_id = ?", (tx_id,)).fetchone()
                if row:
                    entry = float(row["entry_price"])
                    qty = float(row["quantity"])
                    realized_pnl_cad = round((exit_price - entry) * qty, 2)
                    realized_pnl_pct = round(((exit_price - entry) / max(entry, 1e-4)) * 100.0, 2)
                else:
                    realized_pnl_cad = 0.0
                    realized_pnl_pct = 0.0

            conn.execute(
                """
                UPDATE real_ws_positions
                SET status = 'CLOSED',
                    exit_price = ?,
                    exit_reason = ?,
                    realized_pnl_cad = ?,
                    realized_pnl_pct = ?,
                    closed_at = CURRENT_TIMESTAMP
                WHERE tx_id = ?
                """,
                (exit_price, exit_reason, realized_pnl_cad, realized_pnl_pct, tx_id),
            )

    def get_real_ws_history(self, profile_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve complete real trade history for audit/leaderboard."""
        with self.get_connection() as conn:
            if profile_id:
                rows = conn.execute(
                    "SELECT * FROM real_ws_positions WHERE profile_id = ? ORDER BY opened_at DESC LIMIT ?",
                    (str(profile_id).lower(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM real_ws_positions ORDER BY opened_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    # ======================================================================
    #  TradeSense v8 Prediction Markets Sandbox & Audit Storage
    # ======================================================================

    def get_or_create_prediction_account(self, user_id: str, starting_usd: float = 500.0) -> Dict[str, Any]:
        """Get or initialize a dedicated USD Predict Sandbox account for a user."""
        uid = str(user_id).lower().strip()
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM prediction_paper_accounts WHERE user_id = ?",
                (uid,),
            ).fetchone()
            if row:
                return dict(row)
            conn.execute(
                """
                INSERT INTO prediction_paper_accounts (user_id, starting_usd, cash_usd, auto_pilot, max_stake_usd, max_open_events)
                VALUES (?, ?, ?, 1, 5.0, 5)
                """,
                (uid, starting_usd, starting_usd),
            )
            new_row = conn.execute(
                "SELECT * FROM prediction_paper_accounts WHERE user_id = ?",
                (uid,),
            ).fetchone()
            return dict(new_row) if new_row else {"user_id": uid, "starting_usd": starting_usd, "cash_usd": starting_usd, "auto_pilot": 1, "max_stake_usd": 5.0, "max_open_events": 5}

    def update_prediction_account(self, user_id: str, **kwargs) -> None:
        uid = str(user_id).lower().strip()
        self.get_or_create_prediction_account(uid)
        allowed = {"cash_usd", "starting_usd", "auto_pilot", "max_stake_usd", "max_open_events"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return
        set_clause = ", ".join(f"{k} = ?" for k in updates) + ", updated_at = CURRENT_TIMESTAMP"
        vals = list(updates.values()) + [uid]
        with self.get_connection() as conn:
            conn.execute(f"UPDATE prediction_paper_accounts SET {set_clause} WHERE user_id = ?", vals)

    def reset_prediction_account(self, user_id: str, starting_usd: float = 500.0) -> None:
        uid = str(user_id).lower().strip()
        self.get_or_create_prediction_account(uid, starting_usd=starting_usd)
        with self.get_connection() as conn:
            conn.execute("DELETE FROM prediction_paper_positions WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM prediction_paper_trades WHERE user_id = ?", (uid,))
            conn.execute(
                "UPDATE prediction_paper_accounts SET starting_usd = ?, cash_usd = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
                (starting_usd, starting_usd, uid),
            )

    def save_prediction_position(self, pos: Dict[str, Any]) -> int:
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO prediction_paper_positions (
                    user_id, event_ticker, market_ticker, series_ticker, event_title,
                    outcome_label, side, contracts, entry_price_usd, current_price_usd,
                    entry_fee_usd, stake_usd, stake_cad, fx_rate, ai_fair_prob,
                    market_prob_entry, close_time
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(pos["user_id"]).lower(),
                    pos["event_ticker"],
                    pos["market_ticker"],
                    pos["series_ticker"],
                    pos["event_title"],
                    pos["outcome_label"],
                    pos["side"].upper(),
                    float(pos["contracts"]),
                    float(pos["entry_price_usd"]),
                    float(pos.get("current_price_usd", pos["entry_price_usd"])),
                    float(pos.get("entry_fee_usd", 0.0)),
                    float(pos["stake_usd"]),
                    float(pos["stake_cad"]),
                    float(pos.get("fx_rate", 1.39)),
                    float(pos["ai_fair_prob"]),
                    float(pos["market_prob_entry"]),
                    pos.get("close_time"),
                ),
            )
            return int(cur.lastrowid or 0)

    def get_prediction_positions(self, user_id: str) -> List[Dict[str, Any]]:
        uid = str(user_id).lower().strip()
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM prediction_paper_positions WHERE user_id = ? ORDER BY opened_at DESC",
                (uid,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_prediction_position_by_id(self, user_id: str, position_id: int) -> Optional[Dict[str, Any]]:
        uid = str(user_id).lower().strip()
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM prediction_paper_positions WHERE user_id = ? AND id = ?",
                (uid, int(position_id)),
            ).fetchone()
            return dict(row) if row else None

    def update_prediction_position_price(self, position_id: int, current_price_usd: float) -> None:
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE prediction_paper_positions SET current_price_usd = ? WHERE id = ?",
                (float(current_price_usd), int(position_id)),
            )

    def delete_prediction_position(self, position_id: int) -> None:
        with self.get_connection() as conn:
            conn.execute("DELETE FROM prediction_paper_positions WHERE id = ?", (int(position_id),))

    def record_prediction_trade(self, trade: Dict[str, Any]) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO prediction_paper_trades (
                    user_id, event_ticker, market_ticker, event_title, outcome_label,
                    side, contracts, entry_price_usd, exit_price_usd, stake_usd,
                    gross_pnl_usd, fees_usd, net_pnl_usd, net_pnl_cad, roi_pct,
                    ai_fair_prob, market_prob_entry, outcome_won, brier_ai, brier_market,
                    exit_reason, opened_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(trade["user_id"]).lower(),
                    trade["event_ticker"],
                    trade["market_ticker"],
                    trade["event_title"],
                    trade["outcome_label"],
                    trade["side"].upper(),
                    float(trade["contracts"]),
                    float(trade["entry_price_usd"]),
                    float(trade["exit_price_usd"]),
                    float(trade["stake_usd"]),
                    float(trade["gross_pnl_usd"]),
                    float(trade["fees_usd"]),
                    float(trade["net_pnl_usd"]),
                    float(trade["net_pnl_cad"]),
                    float(trade["roi_pct"]),
                    float(trade["ai_fair_prob"]),
                    float(trade["market_prob_entry"]),
                    1 if trade.get("outcome_won") else 0,
                    trade.get("brier_ai"),
                    trade.get("brier_market"),
                    str(trade.get("exit_reason", "EARLY_EXIT")),
                    trade.get("opened_at"),
                ),
            )

    def get_prediction_trades(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        uid = str(user_id).lower().strip()
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM prediction_paper_trades WHERE user_id = ? ORDER BY closed_at DESC LIMIT ?",
                (uid, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_real_predict_fill(self, data: Dict[str, Any]) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO real_ws_predict_fills (
                    tx_id, profile_id, event_ticker, market_ticker, event_title,
                    outcome_label, side, status, entry_price_usd, contracts,
                    stake_usd, stake_cad, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["tx_id"],
                    str(data["profile_id"]).lower(),
                    data.get("event_ticker", ""),
                    data["market_ticker"],
                    data.get("event_title", data["market_ticker"]),
                    data.get("outcome_label", ""),
                    data["side"].upper(),
                    data.get("status", "OPEN"),
                    float(data["entry_price_usd"]),
                    float(data["contracts"]),
                    float(data["stake_usd"]),
                    float(data["stake_cad"]),
                    data.get("notes", ""),
                ),
            )

    def close_real_predict_fill(self, tx_id: str, exit_price_usd: float, fx_rate: float = 1.39) -> None:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT contracts, stake_usd FROM real_ws_predict_fills WHERE tx_id = ?",
                (tx_id,),
            ).fetchone()
            if row:
                contracts = float(row["contracts"])
                stake_usd = float(row["stake_usd"])
                pnl_usd = round((contracts * float(exit_price_usd)) - stake_usd, 2)
                pnl_cad = round(pnl_usd * fx_rate, 2)
            else:
                pnl_usd, pnl_cad = 0.0, 0.0
            conn.execute(
                """
                UPDATE real_ws_predict_fills
                SET status = 'CLOSED',
                    exit_price_usd = ?,
                    realized_pnl_usd = ?,
                    realized_pnl_cad = ?,
                    closed_at = CURRENT_TIMESTAMP
                WHERE tx_id = ?
                """,
                (float(exit_price_usd), pnl_usd, pnl_cad, tx_id),
            )

    def get_real_predict_fills(self, profile_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        uid = str(profile_id).lower().strip()
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM real_ws_predict_fills WHERE profile_id = ? ORDER BY opened_at DESC LIMIT ?",
                (uid, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]


# Global singleton instance
db_manager = DatabaseManager()
_GLOBAL_DB = db_manager


def get_database() -> DatabaseManager:
    """Return the global DatabaseManager singleton instance."""
    global _GLOBAL_DB
    return _GLOBAL_DB
