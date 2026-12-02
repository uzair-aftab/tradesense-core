"""
TradeSense v10 — Core Data Layer
================================
Market OHLCV ingestion (1D / 4h / 1h / 15m), FX normalization, caching,
curated 26-symbol catalog, user profiles, and SQLite WAL persistence.
"""

from src.data.data_feed import DataLake, get_usd_cad_fx
from src.data.cache import DataCache, cache
from src.data.ws_catalog import (
    WealthsimpleCatalog,
    WealthsimpleAsset,
    FeeEstimate,
    WealthsimpleFeeSchedule,
    CURATED_WS_ASSETS,
)
from src.data.database import DatabaseManager, db_manager, get_database
from src.data.profiles import ProfileManager, profile_manager, UserProfile
from src.data.finnhub_client import FinnhubClient, finnhub_client

__all__ = [
    "DataLake",
    "get_usd_cad_fx",
    "DataCache",
    "cache",
    "WealthsimpleCatalog",
    "WealthsimpleAsset",
    "FeeEstimate",
    "WealthsimpleFeeSchedule",
    "CURATED_WS_ASSETS",
    "DatabaseManager",
    "db_manager",
    "get_database",
    "ProfileManager",
    "profile_manager",
    "UserProfile",
    "FinnhubClient",
    "finnhub_client",
]
