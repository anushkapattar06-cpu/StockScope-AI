"""SQLite persistence layer for StockScope (single local database)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "stockscope.db"

_SUPPORTED_COMPANY_SEED: tuple[tuple[str, str, str, str, str, str], ...] = (
    (
        "RELIANCE.NS",
        "Reliance Industries",
        "Energy · Retail · Telecom",
        "NSE",
        "₹",
        "India's largest conglomerate across refining, petrochemicals, Jio telecom, and Reliance Retail.",
    ),
    (
        "TCS.NS",
        "Tata Consultancy Services",
        "Information Technology",
        "NSE",
        "₹",
        "Global IT services, consulting, and enterprise software leader in the Tata Group.",
    ),
    (
        "INFY.NS",
        "Infosys",
        "Information Technology",
        "NSE",
        "₹",
        "Leading Indian multinational offering digital transformation, cloud, and IT consulting.",
    ),
    (
        "BAJFINANCE.NS",
        "Bajaj Finance",
        "Financial Services · NBFC",
        "NSE",
        "₹",
        "Major Indian consumer finance company spanning lending, deposits, and digital payments.",
    ),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def _connect(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Create schema tables if missing and seed supported companies."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS companies (
                symbol TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                sector TEXT NOT NULL,
                exchange TEXT NOT NULL,
                currency TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS historical_prices (
                symbol TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                PRIMARY KEY (symbol, trade_date),
                FOREIGN KEY (symbol) REFERENCES companies(symbol) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS portfolio_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                budget REAL NOT NULL DEFAULT 250000.0,
                risk_preference TEXT NOT NULL DEFAULT 'Moderate',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS portfolio_holdings (
                symbol TEXT PRIMARY KEY,
                company_name TEXT NOT NULL,
                shares REAL NOT NULL CHECK (shares > 0),
                purchase_price REAL NOT NULL CHECK (purchase_price > 0),
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS forecast_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                run_at TEXT NOT NULL,
                as_of_date TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                latest_close REAL NOT NULL,
                rf_pred REAL NOT NULL,
                lstm_pred REAL NOT NULL,
                hybrid_pred REAL NOT NULL,
                rf_weight REAL NOT NULL,
                lstm_weight REAL NOT NULL,
                rf_mae REAL,
                rf_rmse REAL,
                rf_r2 REAL,
                lstm_mae REAL,
                lstm_rmse REAL,
                lstm_r2 REAL,
                hybrid_mae REAL,
                hybrid_rmse REAL,
                hybrid_r2 REAL,
                forecast_series_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (symbol) REFERENCES companies(symbol) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                forecast_run_id INTEGER,
                symbol TEXT NOT NULL,
                created_at TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                reference_price REAL NOT NULL,
                predicted_price REAL NOT NULL,
                expected_change_pct REAL NOT NULL,
                risk_level TEXT NOT NULL,
                annualized_volatility REAL,
                max_drawdown REAL,
                explanation TEXT NOT NULL,
                reasons_json TEXT NOT NULL DEFAULT '[]',
                FOREIGN KEY (forecast_run_id) REFERENCES forecast_runs(id) ON DELETE SET NULL,
                FOREIGN KEY (symbol) REFERENCES companies(symbol) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT '',
                active_symbol TEXT,
                active_page TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                level TEXT NOT NULL,
                source TEXT NOT NULL,
                message TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS company_fundamentals (
                symbol TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                FOREIGN KEY (symbol) REFERENCES companies(symbol) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS contact_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                subject TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'New' CHECK (status IN ('New', 'Reviewed', 'Resolved')),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_watchlists (
                user_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                added_at TEXT NOT NULL,
                PRIMARY KEY (user_id, symbol),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (symbol) REFERENCES companies(symbol) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id INTEGER PRIMARY KEY,
                display_name TEXT NOT NULL DEFAULT '',
                investment_budget REAL NOT NULL DEFAULT 250000.0,
                risk_preference TEXT NOT NULL DEFAULT 'Moderate' CHECK (risk_preference IN ('Conservative', 'Moderate', 'Aggressive')),
                experience_mode TEXT NOT NULL DEFAULT 'Beginner' CHECK (experience_mode IN ('Beginner', 'Advanced')),
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS report_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                as_of_date TEXT NOT NULL,
                hybrid_pred REAL,
                recommendation TEXT NOT NULL DEFAULT 'N/A',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (symbol) REFERENCES companies(symbol) ON DELETE CASCADE
            );
            """
        )

        cols = {
            r[1] for r in conn.execute("PRAGMA table_info(user_preferences)").fetchall()
        }
        if "experience_mode" not in cols:
            conn.execute(
                "ALTER TABLE user_preferences ADD COLUMN experience_mode TEXT NOT NULL DEFAULT 'Beginner'"
            )

        now = _utc_now()
        for symbol, name, sector, exchange, currency, description in _SUPPORTED_COMPANY_SEED:
            conn.execute(
                """
                INSERT INTO companies (symbol, name, sector, exchange, currency, description, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    name = excluded.name,
                    sector = excluded.sector,
                    exchange = excluded.exchange,
                    currency = excluded.currency,
                    description = excluded.description,
                    updated_at = excluded.updated_at
                """,
                (symbol, name, sector, exchange, currency, description, now),
            )

        conn.execute(
            """
            INSERT OR IGNORE INTO portfolio_settings (id, budget, risk_preference, updated_at)
            VALUES (1, 250000.0, 'Moderate', ?)
            """,
            (now,),
        )
    return db_path


def ensure_company_record(
    symbol: str,
    name: str = "",
    sector: str = "Public Equity",
    exchange: str = "NSE",
    currency: str = "₹",
    description: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    sym = symbol.strip().upper()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO companies (symbol, name, sector, exchange, currency, description, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (sym, name or sym, sector, exchange, currency, description, _utc_now()),
        )


def list_companies(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM companies ORDER BY symbol").fetchall()
        return [dict(r) for r in rows]


def save_historical_prices(
    symbol: str,
    df: pd.DataFrame,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist cleaned OHLCV DataFrame rows into historical_prices."""
    if df is None or df.empty:
        return 0
    init_database(db_path)
    sym = symbol.strip().upper()
    ensure_company_record(sym, db_path=db_path)

    rows = [
        (
            sym,
            pd.Timestamp(idx).strftime("%Y-%m-%d"),
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
            float(row["Volume"]),
        )
        for idx, row in df.iterrows()
    ]
    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO historical_prices (symbol, trade_date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, trade_date) DO UPDATE SET
                open = excluded.open,
                high = excluded.high,
                low = excluded.low,
                close = excluded.close,
                volume = excluded.volume
            """,
            rows,
        )
    return len(rows)


def load_historical_prices(
    symbol: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Load persisted OHLCV history for a symbol as a sorted DatetimeIndex DataFrame."""
    init_database(db_path)
    sym = symbol.strip().upper()
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT trade_date, open, high, low, close, volume
            FROM historical_prices
            WHERE symbol = ?
            ORDER BY trade_date ASC
            """,
            (sym,),
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        [
            {
                "Date": pd.Timestamp(r["trade_date"]),
                "Open": float(r["open"]),
                "High": float(r["high"]),
                "Low": float(r["low"]),
                "Close": float(r["close"]),
                "Volume": float(r["volume"]),
            }
            for r in rows
        ]
    ).set_index("Date")
    return df


def load_portfolio_state(db_path: Path = DEFAULT_DB_PATH) -> tuple[float, str, list[dict[str, Any]]]:
    """Return (budget, risk_preference, holdings_list) from SQLite."""
    init_database(db_path)
    with _connect(db_path) as conn:
        settings = conn.execute(
            "SELECT budget, risk_preference FROM portfolio_settings WHERE id = 1"
        ).fetchone()
        holdings = conn.execute(
            "SELECT symbol, company_name, shares, purchase_price, updated_at FROM portfolio_holdings ORDER BY symbol"
        ).fetchall()
    budget = float(settings["budget"]) if settings else 250000.0
    risk_pref = str(settings["risk_preference"]) if settings else "Moderate"
    return budget, risk_pref, [dict(r) for r in holdings]


def save_portfolio_settings(
    budget: float,
    risk_preference: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO portfolio_settings (id, budget, risk_preference, updated_at)
            VALUES (1, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                budget = excluded.budget,
                risk_preference = excluded.risk_preference,
                updated_at = excluded.updated_at
            """,
            (float(budget), str(risk_preference), _utc_now()),
        )


def upsert_portfolio_holding(
    symbol: str,
    company_name: str,
    shares: float,
    purchase_price: float,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    init_database(db_path)
    sym = symbol.strip().upper()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO portfolio_holdings (symbol, company_name, shares, purchase_price, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                company_name = excluded.company_name,
                shares = excluded.shares,
                purchase_price = excluded.purchase_price,
                updated_at = excluded.updated_at
            """,
            (sym, company_name.strip() or sym, float(shares), float(purchase_price), _utc_now()),
        )


def delete_portfolio_holding(symbol: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM portfolio_holdings WHERE symbol = ?", (symbol.strip().upper(),))


def save_forecast_and_recommendation(
    *,
    symbol: str,
    as_of_date: str,
    horizon_days: int,
    latest_close: float,
    rf_pred: float,
    lstm_pred: float,
    hybrid_pred: float,
    rf_weight: float,
    lstm_weight: float,
    rf_metrics: dict[str, float],
    lstm_metrics: dict[str, float],
    hybrid_metrics: dict[str, float],
    forecast_series: dict[str, Any],
    recommendation: str,
    expected_change_pct: float,
    risk_level: str,
    annualized_volatility: float | None,
    max_drawdown: float | None,
    explanation: str,
    reasons: list[str],
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist one completed analysis snapshot (forecast + recommendation)."""
    init_database(db_path)
    sym = symbol.strip().upper()
    ensure_company_record(sym, db_path=db_path)
    now = _utc_now()

    with _connect(db_path) as conn:
        # Avoid spamming duplicate rows for the exact same (symbol, as_of_date, horizon_days, recommendation).
        existing = conn.execute(
            """
            SELECT f.id
            FROM forecast_runs f
            JOIN recommendations r ON r.forecast_run_id = f.id
            WHERE f.symbol = ? AND f.as_of_date = ? AND f.horizon_days = ?
              AND ABS(f.hybrid_pred - ?) < 0.01 AND r.recommendation = ?
            ORDER BY f.id DESC LIMIT 1
            """,
            (sym, as_of_date, int(horizon_days), float(hybrid_pred), str(recommendation)),
        ).fetchone()
        if existing:
            return int(existing["id"])

        cur = conn.execute(
            """
            INSERT INTO forecast_runs (
                symbol, run_at, as_of_date, horizon_days, latest_close,
                rf_pred, lstm_pred, hybrid_pred, rf_weight, lstm_weight,
                rf_mae, rf_rmse, rf_r2,
                lstm_mae, lstm_rmse, lstm_r2,
                hybrid_mae, hybrid_rmse, hybrid_r2,
                forecast_series_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sym,
                now,
                as_of_date,
                int(horizon_days),
                float(latest_close),
                float(rf_pred),
                float(lstm_pred),
                float(hybrid_pred),
                float(rf_weight),
                float(lstm_weight),
                rf_metrics.get("mae"),
                rf_metrics.get("rmse"),
                rf_metrics.get("r2"),
                lstm_metrics.get("mae"),
                lstm_metrics.get("rmse"),
                lstm_metrics.get("r2"),
                hybrid_metrics.get("mae"),
                hybrid_metrics.get("rmse"),
                hybrid_metrics.get("r2"),
                json.dumps(forecast_series, default=str),
            ),
        )
        run_id = int(cur.lastrowid)
        conn.execute(
            """
            INSERT INTO recommendations (
                forecast_run_id, symbol, created_at, recommendation,
                reference_price, predicted_price, expected_change_pct,
                risk_level, annualized_volatility, max_drawdown,
                explanation, reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                sym,
                now,
                str(recommendation),
                float(latest_close),
                float(hybrid_pred),
                float(expected_change_pct),
                str(risk_level),
                annualized_volatility,
                max_drawdown,
                str(explanation),
                json.dumps(list(reasons)),
            ),
        )
    return run_id


def get_recent_analyses(
    limit: int = 12,
    symbol: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return recent saved forecast + recommendation records newest-first."""
    init_database(db_path)
    with _connect(db_path) as conn:
        if symbol:
            rows = conn.execute(
                """
                SELECT f.id, f.symbol, f.run_at, f.as_of_date, f.horizon_days,
                       f.latest_close, f.rf_pred, f.lstm_pred, f.hybrid_pred,
                       f.rf_weight, f.lstm_weight,
                       f.hybrid_mae, f.hybrid_rmse, f.hybrid_r2,
                       r.recommendation, r.expected_change_pct, r.risk_level, r.explanation
                FROM forecast_runs f
                LEFT JOIN recommendations r ON r.forecast_run_id = f.id
                WHERE f.symbol = ?
                ORDER BY f.id DESC
                LIMIT ?
                """,
                (symbol.strip().upper(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT f.id, f.symbol, f.run_at, f.as_of_date, f.horizon_days,
                       f.latest_close, f.rf_pred, f.lstm_pred, f.hybrid_pred,
                       f.rf_weight, f.lstm_weight,
                       f.hybrid_mae, f.hybrid_rmse, f.hybrid_r2,
                       r.recommendation, r.expected_change_pct, r.risk_level, r.explanation
                FROM forecast_runs f
                LEFT JOIN recommendations r ON r.forecast_run_id = f.id
                ORDER BY f.id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    return [dict(r) for r in rows]


def save_chat_message(
    session_id: str,
    role: str,
    content: str,
    mode: str = "",
    active_symbol: str | None = None,
    active_page: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, mode, active_symbol, active_page, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(session_id),
                str(role),
                str(content),
                str(mode),
                active_symbol,
                active_page,
                _utc_now(),
            ),
        )


def load_chat_history(
    session_id: str,
    limit: int = 40,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, str]]:
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT role, content, mode
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (str(session_id), int(limit)),
        ).fetchall()
    return [{"role": str(r["role"]), "content": str(r["content"]), "mode": str(r["mode"])} for r in rows]


def clear_chat_history(session_id: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (str(session_id),))


# ------------------------------------------------------------------ #
#  Users, Logging, Company Admin & Monitoring Queries                #
# ------------------------------------------------------------------ #

def upsert_company(
    symbol: str,
    name: str,
    sector: str,
    exchange: str = "NSE",
    currency: str = "₹",
    description: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Create or update a supported company record."""
    init_database(db_path)
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("Ticker symbol is required.")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO companies (symbol, name, sector, exchange, currency, description, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                name = excluded.name,
                sector = excluded.sector,
                exchange = excluded.exchange,
                currency = excluded.currency,
                description = excluded.description,
                updated_at = excluded.updated_at
            """,
            (sym, name.strip() or sym, sector.strip() or "Public Equity", exchange.strip() or "NSE", currency.strip() or "₹", description.strip(), _utc_now()),
        )


def create_user(
    username: str,
    password_hash: str,
    *,
    email: str | None = None,
    role: str = "user",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a new user record. Role must be 'user' or 'admin'."""
    init_database(db_path)
    uname = username.strip().lower()
    if not uname:
        raise ValueError("Username is required.")
    if role not in ("user", "admin"):
        raise ValueError("Role must be 'user' or 'admin'.")
    clean_email = email.strip().lower() if email and email.strip() else None
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO users (username, email, password_hash, role, is_active, created_at)
            VALUES (?, ?, ?, ?, 1, ?)
            """,
            (uname, clean_email, password_hash, role, _utc_now()),
        )
        return int(cur.lastrowid)


def get_user_by_username(username: str, db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    init_database(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()
        return dict(row) if row else None


def get_user_by_identifier(identifier: str, db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Look up a user by either username or email (case-insensitive)."""
    cleaned = identifier.strip().lower()
    if not cleaned:
        return None
    init_database(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ? LIMIT 1",
            (cleaned, cleaned),
        ).fetchone()
        return dict(row) if row else None


def list_users(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return user records WITHOUT password hashes for safe admin display."""
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, username, email, role, is_active, created_at, last_login_at
            FROM users
            ORDER BY id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def count_admins(db_path: Path = DEFAULT_DB_PATH) -> int:
    init_database(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM users WHERE role = 'admin' AND is_active = 1"
        ).fetchone()
        return int(row["c"]) if row else 0


def record_user_login(user_id: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?",
            (_utc_now(), int(user_id)),
        )


def update_user_role(user_id: int, new_role: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    if new_role not in ("user", "admin"):
        raise ValueError("Role must be 'user' or 'admin'.")
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, int(user_id)))


def set_user_active(user_id: int, is_active: bool, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE users SET is_active = ? WHERE id = ?",
            (1 if is_active else 0, int(user_id)),
        )


def log_system_event(
    level: str,
    source: str,
    message: str,
    details: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Record a real application event or error into SQLite system_logs."""
    init_database(db_path)
    norm_level = level.strip().upper()
    if norm_level not in ("INFO", "WARNING", "ERROR"):
        norm_level = "INFO"
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO system_logs (level, source, message, details, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (norm_level, source.strip() or "app", str(message), str(details), _utc_now()),
        )


def get_system_logs(
    level: str | None = None,
    limit: int = 50,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    init_database(db_path)
    with _connect(db_path) as conn:
        if level and level.upper() in ("INFO", "WARNING", "ERROR"):
            rows = conn.execute(
                """
                SELECT id, level, source, message, details, created_at
                FROM system_logs
                WHERE level = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (level.upper(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, level, source, message, details, created_at
                FROM system_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]


def get_stock_data_status(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return real per-company OHLCV coverage from historical_prices."""
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.symbol, c.name, c.exchange,
                   COUNT(h.trade_date) AS row_count,
                   MIN(h.trade_date) AS first_date,
                   MAX(h.trade_date) AS last_date
            FROM companies c
            LEFT JOIN historical_prices h ON h.symbol = c.symbol
            GROUP BY c.symbol
            ORDER BY c.symbol
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_recommendation_counts(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT recommendation, COUNT(*) AS cnt FROM recommendations GROUP BY recommendation"
        ).fetchall()
    counts = {"BUY": 0, "HOLD": 0, "SELL": 0}
    for r in rows:
        counts[str(r["recommendation"]).upper()] = int(r["cnt"])
    return counts


def get_database_stats(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return live SQLite health check, file size, version, and per-table row counts."""
    init_database(db_path)
    tables = (
        "users",
        "companies",
        "historical_prices",
        "portfolio_settings",
        "portfolio_holdings",
        "forecast_runs",
        "recommendations",
        "chat_messages",
        "system_logs",
        "company_fundamentals",
        "contact_messages",
        "user_watchlists",
        "user_preferences",
        "report_history",
    )
    table_counts: dict[str, int] = {}
    with _connect(db_path) as conn:
        conn.execute("SELECT 1").fetchone()
        sqlite_version = str(conn.execute("SELECT sqlite_version()").fetchone()[0])
        for t in tables:
            table_counts[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
    size_bytes = db_path.stat().st_size if db_path.exists() else 0
    return {
        "connected": True,
        "engine": "SQLite",
        "sqlite_version": sqlite_version,
        "db_filename": db_path.name,
        "size_kb": round(size_bytes / 1024.0, 2),
        "table_counts": table_counts,
    }


def save_company_fundamentals(
    symbol: str,
    payload: dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Persist fetched fundamental metrics JSON for a company."""
    init_database(db_path)
    sym = symbol.strip().upper()
    ensure_company_record(sym, db_path=db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO company_fundamentals (symbol, payload_json, fetched_at)
            VALUES (?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                payload_json = excluded.payload_json,
                fetched_at = excluded.fetched_at
            """,
            (sym, json.dumps(payload, default=str), _utc_now()),
        )


def load_company_fundamentals(
    symbol: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    init_database(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM company_fundamentals WHERE symbol = ?",
            (symbol.strip().upper(),),
        ).fetchone()
    if not row:
        return None
    try:
        return dict(json.loads(str(row["payload_json"])))
    except Exception:
        return None


def load_all_company_fundamentals(db_path: Path = DEFAULT_DB_PATH) -> dict[str, dict[str, Any]]:
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT symbol, payload_json FROM company_fundamentals").fetchall()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        try:
            out[str(r["symbol"])] = dict(json.loads(str(r["payload_json"])))
        except Exception:
            continue
    return out


# ------------------------------------------------------------------ #
#  Contact Enquiries (admin-only read/manage)                        #
# ------------------------------------------------------------------ #

def save_contact_message(
    name: str,
    email: str,
    subject: str,
    message: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist a validated contact enquiry into SQLite contact_messages."""
    init_database(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO contact_messages (name, email, subject, message, status, created_at)
            VALUES (?, ?, ?, ?, 'New', ?)
            """,
            (name.strip(), email.strip().lower(), subject.strip(), message.strip(), _utc_now()),
        )
        return int(cur.lastrowid)


def list_contact_messages(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all contact enquiries newest-first (intended for admin dashboard only)."""
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, name, email, subject, message, status, created_at
            FROM contact_messages
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def update_contact_status(
    message_id: int,
    status: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    if status not in ("New", "Reviewed", "Resolved"):
        raise ValueError("Status must be 'New', 'Reviewed', or 'Resolved'.")
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE contact_messages SET status = ? WHERE id = ?",
            (status, int(message_id)),
        )


# ------------------------------------------------------------------ #
#  Per-User Watchlists, Preferences & PDF Report History             #
# ------------------------------------------------------------------ #

def get_user_watchlist(user_id: int, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return watchlist entries strictly owned by user_id."""
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT w.symbol, c.name, c.sector, c.exchange, c.currency, w.added_at
            FROM user_watchlists w
            JOIN companies c ON c.symbol = w.symbol
            WHERE w.user_id = ?
            ORDER BY w.added_at DESC
            """,
            (int(user_id),),
        ).fetchall()
    return [dict(r) for r in rows]


def add_to_user_watchlist(user_id: int, symbol: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_database(db_path)
    sym = symbol.strip().upper()
    ensure_company_record(sym, db_path=db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO user_watchlists (user_id, symbol, added_at)
            VALUES (?, ?, ?)
            """,
            (int(user_id), sym, _utc_now()),
        )


def remove_from_user_watchlist(user_id: int, symbol: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_database(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "DELETE FROM user_watchlists WHERE user_id = ? AND symbol = ?",
            (int(user_id), symbol.strip().upper()),
        )


def get_user_preferences(user_id: int, db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return user preferences strictly owned by user_id (or sensible defaults)."""
    init_database(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT user_id, display_name, investment_budget, risk_preference, experience_mode, updated_at
            FROM user_preferences
            WHERE user_id = ?
            """,
            (int(user_id),),
        ).fetchone()
    if row:
        data = dict(row)
        if data.get("experience_mode") not in ("Beginner", "Advanced"):
            data["experience_mode"] = "Beginner"
        return data
    return {
        "user_id": int(user_id),
        "display_name": "",
        "investment_budget": 250000.0,
        "risk_preference": "Moderate",
        "experience_mode": "Beginner",
        "updated_at": "",
    }


def save_user_preferences(
    user_id: int,
    *,
    display_name: str,
    investment_budget: float,
    risk_preference: str,
    experience_mode: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    if risk_preference not in ("Conservative", "Moderate", "Aggressive"):
        raise ValueError("Risk preference must be Conservative, Moderate, or Aggressive.")
    if investment_budget < 0:
        raise ValueError("Investment budget cannot be negative.")
    init_database(db_path)
    if experience_mode is None:
        existing = get_user_preferences(user_id, db_path)
        mode_val = existing.get("experience_mode", "Beginner")
    else:
        if experience_mode not in ("Beginner", "Advanced"):
            raise ValueError("Experience mode must be Beginner or Advanced.")
        mode_val = experience_mode
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO user_preferences (user_id, display_name, investment_budget, risk_preference, experience_mode, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                display_name = excluded.display_name,
                investment_budget = excluded.investment_budget,
                risk_preference = excluded.risk_preference,
                experience_mode = excluded.experience_mode,
                updated_at = excluded.updated_at
            """,
            (
                int(user_id),
                display_name.strip(),
                float(investment_budget),
                risk_preference,
                mode_val,
                _utc_now(),
            ),
        )


def update_user_email(user_id: int, email: str | None, db_path: Path = DEFAULT_DB_PATH) -> None:
    init_database(db_path)
    clean = email.strip().lower() if email and email.strip() else None
    with _connect(db_path) as conn:
        conn.execute("UPDATE users SET email = ? WHERE id = ?", (clean, int(user_id)))


def save_report_history(
    user_id: int,
    symbol: str,
    as_of_date: str,
    hybrid_pred: float | None,
    recommendation: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    init_database(db_path)
    sym = symbol.strip().upper()
    ensure_company_record(sym, db_path=db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO report_history (user_id, symbol, as_of_date, hybrid_pred, recommendation, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (int(user_id), sym, str(as_of_date), hybrid_pred, str(recommendation), _utc_now()),
        )
        return int(cur.lastrowid)


def get_user_report_history(user_id: int, limit: int = 15, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_database(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, symbol, as_of_date, hybrid_pred, recommendation, created_at
            FROM report_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(user_id), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


