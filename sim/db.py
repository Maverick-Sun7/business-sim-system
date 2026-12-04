from __future__ import annotations

import hashlib
import hmac
import json
import math
import multiprocessing
import os
import secrets
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from .defaults import DEFAULT_MARKETS, DEFAULT_SETTINGS, GLOBAL_SETTING_LABELS


BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("SIM_DB_PATH", BASE_DIR / "data" / "sim.db"))
LOCAL_BOT_ONLY = os.environ.get("SIM_LOCAL_BOT_ONLY") == "1"
DB_API_VERSION = 17
OBOS_PRESET_NAME = "25人OBOS"
SMALL_FIELD_PRESET_NAME = "3人2000场"
KDS_SETTING_FIELDS = {key: label for key, label in GLOBAL_SETTING_LABELS.items()
                      if key not in {"total_rounds", "round_duration_minutes"}}
KDS_MARKET_FIELDS = (
    "city", "home_enabled", "max_loan", "min_loan", "interest_rate",
    "worker_initial_salary", "engineer_initial_salary", "component_material",
    "product_material", "component_storage", "product_storage", "population",
    "penetration", "initial_avg_price", "max_price", "transport_cost",
    "worker_training_cost", "engineer_training_cost",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def one(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
    return conn.execute(sql, params).fetchone()


def all_rows(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    return conn.execute(sql, params).fetchall()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, rounds_text, salt_hex, expected_hex = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(rounds_text)
        )
        return hmac.compare_digest(actual.hex(), expected_hex)
    except (TypeError, ValueError):
        return False


def get_setting(conn: sqlite3.Connection, key: str, default: Any = None, cast: type = float) -> Any:
    row = one(conn, "SELECT value FROM settings WHERE key=?", (key,))
    if row is None:
        return default
    value = row["value"]
    if cast is str:
        return value
    if cast is int:
        return int(float(value))
    if cast is float:
        return float(value)
    return value


def set_setting(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT INTO settings(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )


def settings_dict(conn: sqlite3.Connection) -> dict[str, float | int | str]:
    result: dict[str, float | int | str] = {}
    for key, default in DEFAULT_SETTINGS.items():
        result[key] = get_setting(conn, key, default, type(default))
    return result


def salary_ma_large_threshold(markets, worker_averages=None, engineer_averages=None) -> float:
    """Midpoint of each role's city salary extremes, then midpoint of roles."""
    rows = list(markets)
    if not rows:
        raise ValueError("计算 MA 默认门槛需要至少一个城市。")
    wages = [[float((averages or {}).get(row["city"], row[key])) for row in rows]
             for key, averages in (("worker_initial_salary", worker_averages),
                                   ("engineer_initial_salary", engineer_averages))]
    if any(not math.isfinite(value) or value < 0 for role in wages for value in role):
        raise ValueError("城市工资必须是有效的非负数字。")
    return sum(min(role) + max(role) for role in wages) / 4.0 * 0.2


def sync_auto_ma_threshold(conn: sqlite3.Connection) -> None:
    if get_setting(conn, "cpi_ma_threshold_auto", 0, int):
        threshold = salary_ma_large_threshold(all_rows(conn, "SELECT * FROM market_config"))
        set_setting(conn, "cpi_ma_large_threshold", threshold)


def kds_snapshot(conn: sqlite3.Connection) -> dict[str, Any]:
    from .fluctuations import plans
    snapshot = {
        "version": 1,
        "fluctuation_plan": plans(conn),
        "settings": {key: get_setting(conn, key, DEFAULT_SETTINGS[key], type(DEFAULT_SETTINGS[key]))
                     for key in KDS_SETTING_FIELDS},
        "markets": [dict(row) for row in all_rows(
            conn, f"SELECT {','.join(KDS_MARKET_FIELDS)} FROM market_config ORDER BY city"
        )],
    }
    if snapshot["settings"]["cpi_ma_threshold_auto"]:
        snapshot["settings"]["cpi_ma_large_threshold"] = salary_ma_large_threshold(snapshot["markets"])
    return snapshot


def _kds_number(value: Any, label: str, *, integer: bool = False) -> float | int:
    if type(value) not in (int, float) or not 0 <= value <= 9_007_199_254_740_991:
        raise ValueError(f"{label} 必须是有效的非负数字。")
    if integer and int(value) != value:
        raise ValueError(f"{label} 必须是整数。")
    return int(value) if integer else float(value)


def _validate_kds_snapshot(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or type(payload.get("version")) is not int or payload["version"] != 1:
        raise ValueError("不支持的 KDS 文件版本。")
    settings, markets = payload.get("settings"), payload.get("markets")
    # Existing exported presets predate the optional salary trial setting.
    if isinstance(settings, dict) and "cpi_ma_salary_exponent" not in settings:
        settings = {**settings, "cpi_ma_salary_exponent": DEFAULT_SETTINGS["cpi_ma_salary_exponent"]}
    if isinstance(settings, dict) and "national_fluctuations_enabled" not in settings:
        settings = {**settings, "national_fluctuations_enabled": 0}
    # Legacy user exports retain their explicit threshold; bundled defaults opt in.
    if isinstance(settings, dict) and "cpi_ma_threshold_auto" not in settings:
        settings = {**settings, "cpi_ma_threshold_auto": 0}
    if not isinstance(settings, dict) or set(settings) != set(KDS_SETTING_FIELDS):
        raise ValueError("KDS 全局参数不完整或包含未知字段，请使用本系统导出的预设 JSON。")
    settings = {key: _kds_number(settings[key], label, integer=type(DEFAULT_SETTINGS[key]) is int)
                for key, label in KDS_SETTING_FIELDS.items()}
    if settings["national_fluctuations_enabled"] not in (0, 1):
        raise ValueError("国赛波动开关只能为 0 或 1。")
    if settings["cpi_ma_threshold_auto"] not in (0, 1):
        raise ValueError("MA 自动门槛开关只能为 0 或 1。")
    if settings["cpi_ma_salary_exponent"] > 4.0:
        raise ValueError("MA 工资修正强度必须在 0 到 4 之间。")
    positive = ("component_workers", "component_hours", "product_engineers", "product_hours",
                "components_per_product", "loan_asset_threshold")
    if any(settings[key] <= 0 for key in positive):
        raise ValueError("生产配方和贷款净资产阈值必须大于 0。")
    if settings["salary_min"] > settings["salary_max"] or settings["price_min"] > settings["price_max"]:
        raise ValueError("工资或售价的最低值不能高于最高值。")
    if not isinstance(markets, list) or not markets:
        raise ValueError("KDS 必须包含至少一个城市。")
    validated, cities = [], set()
    for row in markets:
        if not isinstance(row, dict) or set(row) != set(KDS_MARKET_FIELDS):
            raise ValueError("城市参数不完整或包含未知字段。")
        city = row["city"]
        if not isinstance(city, str) or not city or city.strip() != city or city in cities:
            raise ValueError("城市名称不能为空、重复或带首尾空格。")
        record = {"city": city, **{
            key: _kds_number(row[key], f"{city} · {key}", integer=key == "home_enabled")
            for key in KDS_MARKET_FIELDS[1:]
        }}
        if record["home_enabled"] not in (0, 1) or record["min_loan"] > record["max_loan"]:
            raise ValueError(f"{city} 的主场开关或贷款区间无效。")
        cities.add(city)
        validated.append(record)
    if settings["cpi_ma_threshold_auto"]:
        settings["cpi_ma_large_threshold"] = salary_ma_large_threshold(validated)
    from .fluctuations import validate_plan
    return {"version": 1, "settings": settings, "markets": sorted(validated, key=lambda r: r["city"]),
            "fluctuation_plan": validate_plan(payload.get("fluctuation_plan", []))}


def save_kds_preset(conn: sqlite3.Connection, name: str, payload: Any = None) -> None:
    name = name.strip()
    if not 1 <= len(name) <= 80 or not name.isprintable():
        raise ValueError("请输入 1–80 个字符的预设名称。")
    if payload is None and not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    snapshot = _validate_kds_snapshot(kds_snapshot(conn) if payload is None else payload)
    result = conn.execute(
        "INSERT INTO kds_presets(name,payload_json,created_at) VALUES(?,?,?) ON CONFLICT(name) DO NOTHING",
        (name, json.dumps(snapshot, ensure_ascii=False, allow_nan=False), now_iso()),
    )
    if not result.rowcount:
        raise ValueError(f"预设「{name}」已经存在，请换一个名字。")


def _seed_kds_presets(conn: sqlite3.Connection) -> None:
    # Identify the current small-field sheet from its public values, but save exclusively
    # from the real database before loading the bundled fallback.
    snapshot = kds_snapshot(conn)
    observed = [(r["city"], r["population"], r["initial_avg_price"], r["max_loan"]) for r in snapshot["markets"]]
    formula_and_prices = ("component_workers", "component_hours", "product_engineers", "product_hours",
                          "components_per_product", "price_min", "price_max")
    if (observed == [("深圳", 1_500_000, 840, 2_400_000), ("苏州", 6_000_000, 710, 1_500_000)]
            and tuple(snapshot["settings"][key] for key in formula_and_prices) == (3, 2, 1, 4, 2, 320, 2_000)
            and not one(conn, "SELECT 1 FROM kds_presets WHERE name=?", (SMALL_FIELD_PRESET_NAME,))):
        # Preserve the exact saved snapshot, even if a legacy editor accepted a
        # parameter that must be corrected before the preset can be applied.
        conn.execute(
            "INSERT INTO kds_presets(name,payload_json,created_at) VALUES(?,?,?) ON CONFLICT(name) DO NOTHING",
            (SMALL_FIELD_PRESET_NAME, json.dumps(snapshot, ensure_ascii=False), now_iso()),
        )

    # Seed new sheets into existing installations. Custom presets and the
    # active match are preserved; unchanged bundled defaults can be upgraded.
    for bundled in sorted(Path(__file__).with_name("kds_presets").glob("*.json")):
        payload = json.loads(bundled.read_text(encoding="utf-8"))
        name = payload["name"]
        if not one(conn, "SELECT 1 FROM kds_presets WHERE name=?", (name,)):
            save_kds_preset(conn, name, payload)
        else:
            # Upgrade only unchanged bundled defaults, never a customised preset.
            stored = json.loads(one(conn, "SELECT payload_json FROM kds_presets WHERE name=?", (name,))[0])
            if "cpi_ma_threshold_auto" not in stored.get("settings", {}):
                try:
                    old = _validate_kds_snapshot(stored)
                except (ValueError, TypeError, KeyError):
                    # Legacy archives may need repair before they can be applied.
                    continue
                legacy = _validate_kds_snapshot(payload)
                legacy["settings"].update(cpi_ma_threshold_auto=0, cpi_ma_large_threshold=1300.0)
                if old == legacy:
                    conn.execute("UPDATE kds_presets SET payload_json=? WHERE name=?",
                                 (json.dumps(_validate_kds_snapshot(payload), ensure_ascii=False), name))


def apply_kds_preset(conn: sqlite3.Connection, name: str, *, rebuild_bot_roster: bool = False) -> None:
    conn.execute("BEGIN IMMEDIATE")
    stored = one(conn, "SELECT payload_json FROM kds_presets WHERE name=?", (name,))
    if stored is None:
        raise ValueError("该预设已找不到，请重新选择。")
    payload = _validate_kds_snapshot(json.loads(stored["payload_json"]))
    if any(one(conn, sql) for sql in (
        "SELECT 1 FROM rounds WHERE status<>'waiting' OR starts_at IS NOT NULL LIMIT 1",
        "SELECT 1 FROM decisions LIMIT 1", "SELECT 1 FROM results LIMIT 1",
        "SELECT 1 FROM city_results LIMIT 1", "SELECT 1 FROM market_round_stats LIMIT 1",
    )):
        raise ValueError("只能在开赛前套用预设；当前比赛或已有决策不会被覆盖。")
    if rebuild_bot_roster and one(conn, "SELECT 1 FROM companies WHERE is_bot=0 LIMIT 1"):
        raise ValueError("只允许为全 Bot 阵容重新选择主场。")
    cities = {row["city"] for row in payload["markets"]}
    homes = {row["city"] for row in payload["markets"] if row["home_enabled"]}
    unavailable = {row["home_city"] for row in all_rows(
        conn, "SELECT DISTINCT home_city FROM companies WHERE home_city IS NOT NULL AND home_city<>''"
    )} - homes
    if unavailable and not rebuild_bot_roster:
        raise ValueError(f"已有队伍选择了预设不支持的主场：{'、'.join(sorted(unavailable))}。请先调整这些主场。")
    if (not rebuild_bot_roster and {row["city"] for row in all_rows(conn, "SELECT DISTINCT city FROM agents UNION SELECT DISTINCT city FROM city_decisions")} - cities):
        raise ValueError("有 Agent 或城市决策仍关联被移除的城市，未套用预设。")
    if rebuild_bot_roster and (not homes or one(conn, "SELECT 1 FROM city_decisions LIMIT 1")):
        raise ValueError("套用预设需要至少一个可选主场，且不能有已保存的城市决策。")
    if rebuild_bot_roster:
        conn.execute("DELETE FROM agents")
    prior_cash = get_setting(conn, "initial_cash", DEFAULT_SETTINGS["initial_cash"])
    for key, value in payload["settings"].items():
        set_setting(conn, key, value)
    assignments = ",".join(f"{field}=excluded.{field}" for field in KDS_MARKET_FIELDS[1:])
    from .fluctuations import save_plans
    save_plans(conn, payload.get("fluctuation_plan", []))
    placeholders = ",".join("?" for _ in KDS_MARKET_FIELDS)
    conn.executemany(
        f"INSERT INTO market_config({','.join(KDS_MARKET_FIELDS)}) VALUES({placeholders}) "
        f"ON CONFLICT(city) DO UPDATE SET {assignments}",
        [tuple(row[field] for field in KDS_MARKET_FIELDS) for row in payload["markets"]],
    )
    conn.executemany("DELETE FROM market_config WHERE city=?", [(row["city"],) for row in all_rows(
        conn, "SELECT city FROM market_config") if row["city"] not in cities])
    sync_auto_ma_threshold(conn)
    conn.execute("UPDATE companies SET cash=? WHERE cash=?", (payload["settings"]["initial_cash"], prior_cash))
    if rebuild_bot_roster:
        ranked_homes = ranked_bot_home_cities(conn)
        regular_homes = sorted(homes)
        strong_homes = ranked_homes or regular_homes
        for company in all_rows(conn, "SELECT id,is_super_bot,bot_profile FROM companies ORDER BY id"):
            pool = strong_homes if company["is_super_bot"] else regular_homes
            home = pool[int(company["bot_profile"] or 0) % len(pool)]
            conn.execute("UPDATE companies SET home_city=? WHERE id=?", (home, company["id"]))
            conn.execute("INSERT INTO agents(company_id,city,count) VALUES(?,?,1)", (company["id"], home))


def init_db() -> None:
    with connect() as conn:
        from .fluctuations import create_tables
        create_tables(conn)
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS settings(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS kds_presets(
                name TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS companies(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT UNIQUE NOT NULL COLLATE NOCASE,
                name TEXT NOT NULL COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                home_city TEXT,
                cash REAL NOT NULL DEFAULT 0,
                debt REAL NOT NULL DEFAULT 0,
                patents INTEGER NOT NULL DEFAULT 0,
                research_balance REAL NOT NULL DEFAULT 0,
                component_inventory INTEGER NOT NULL DEFAULT 0,
                product_inventory INTEGER NOT NULL DEFAULT 0,
                is_bot INTEGER NOT NULL DEFAULT 0,
                is_super_bot INTEGER NOT NULL DEFAULT 0,
                is_disruptor_bot INTEGER NOT NULL DEFAULT 0,
                bot_profile INTEGER NOT NULL DEFAULT 0,
                component_storage_capacity INTEGER NOT NULL DEFAULT 0,
                product_storage_capacity INTEGER NOT NULL DEFAULT 0,
                setup_submitted_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS employee_cohorts(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('worker','engineer')),
                count INTEGER NOT NULL CHECK(count >= 0),
                hire_round INTEGER NOT NULL,
                FOREIGN KEY(company_id) REFERENCES companies(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS genius_mode_grants(
                company_id INTEGER PRIMARY KEY REFERENCES companies(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS market_config(
                city TEXT PRIMARY KEY,
                home_enabled INTEGER NOT NULL DEFAULT 1,
                max_loan REAL NOT NULL,
                min_loan REAL NOT NULL DEFAULT 0,
                interest_rate REAL NOT NULL,
                worker_initial_salary REAL NOT NULL,
                engineer_initial_salary REAL NOT NULL,
                component_material REAL NOT NULL,
                product_material REAL NOT NULL,
                component_storage REAL NOT NULL,
                product_storage REAL NOT NULL,
                population REAL NOT NULL,
                penetration REAL NOT NULL,
                initial_avg_price REAL NOT NULL,
                max_price REAL NOT NULL,
                transport_cost REAL NOT NULL DEFAULT 0,
                worker_training_cost REAL NOT NULL DEFAULT 0,
                engineer_training_cost REAL NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS rounds(
                round_no INTEGER PRIMARY KEY,
                status TEXT NOT NULL CHECK(status IN ('waiting','open','paused','settled')),
                starts_at TEXT,
                ends_at TEXT,
                settled_at TEXT
            );
            CREATE TABLE IF NOT EXISTS decisions(
                company_id INTEGER NOT NULL,
                round_no INTEGER NOT NULL,
                loan_change REAL NOT NULL DEFAULT 0,
                worker_delta INTEGER NOT NULL DEFAULT 0,
                worker_salary REAL NOT NULL DEFAULT 0,
                engineer_delta INTEGER NOT NULL DEFAULT 0,
                engineer_salary REAL NOT NULL DEFAULT 0,
                management_investment REAL NOT NULL DEFAULT 0,
                production_volume INTEGER NOT NULL DEFAULT 0,
                quality_investment REAL NOT NULL DEFAULT 0,
                research_investment REAL NOT NULL DEFAULT 0,
                submitted_at TEXT,
                is_draft INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(company_id,round_no),
                FOREIGN KEY(company_id) REFERENCES companies(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS city_decisions(
                company_id INTEGER NOT NULL,
                round_no INTEGER NOT NULL,
                city TEXT NOT NULL,
                agent_delta INTEGER NOT NULL DEFAULT 0,
                marketing_investment REAL NOT NULL DEFAULT 0,
                price REAL NOT NULL DEFAULT 0,
                order_report INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(company_id,round_no,city),
                FOREIGN KEY(company_id) REFERENCES companies(id) ON DELETE CASCADE,
                FOREIGN KEY(city) REFERENCES market_config(city) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS agents(
                company_id INTEGER NOT NULL,
                city TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0 CHECK(count >= 0),
                PRIMARY KEY(company_id,city),
                FOREIGN KEY(company_id) REFERENCES companies(id) ON DELETE CASCADE,
                FOREIGN KEY(city) REFERENCES market_config(city) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS results(
                company_id INTEGER NOT NULL,
                round_no INTEGER NOT NULL,
                total_assets REAL NOT NULL,
                debt REAL NOT NULL,
                net_assets REAL NOT NULL,
                cash REAL NOT NULL,
                sales_revenue REAL NOT NULL,
                total_cost REAL NOT NULL,
                net_profit REAL NOT NULL,
                produced INTEGER NOT NULL,
                sold INTEGER NOT NULL,
                inventory INTEGER NOT NULL,
                ma_index REAL NOT NULL,
                qi_index REAL NOT NULL,
                research_success INTEGER NOT NULL DEFAULT 0,
                report_json TEXT NOT NULL,
                PRIMARY KEY(company_id,round_no),
                FOREIGN KEY(company_id) REFERENCES companies(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS city_results(
                company_id INTEGER NOT NULL,
                round_no INTEGER NOT NULL,
                city TEXT NOT NULL,
                cpi REAL NOT NULL,
                cpi_units REAL NOT NULL,
                sold INTEGER NOT NULL,
                revenue REAL NOT NULL,
                price REAL NOT NULL,
                marketing REAL NOT NULL,
                market_share REAL NOT NULL,
                breakdown_json TEXT NOT NULL,
                PRIMARY KEY(company_id,round_no,city),
                FOREIGN KEY(company_id) REFERENCES companies(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS market_round_stats(
                city TEXT NOT NULL,
                round_no INTEGER NOT NULL,
                base_average_price REAL NOT NULL,
                average_price REAL NOT NULL,
                market_size REAL NOT NULL,
                player_total_volume REAL NOT NULL,
                PRIMARY KEY(city,round_no),
                FOREIGN KEY(city) REFERENCES market_config(city) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS round_snapshots(
                round_no INTEGER PRIMARY KEY,
                snapshot_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS round_bonuses(
                company_id INTEGER NOT NULL,
                round_no INTEGER NOT NULL,
                amount REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                PRIMARY KEY(company_id,round_no),
                FOREIGN KEY(company_id) REFERENCES companies(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS ai_training_runtime(
                id INTEGER PRIMARY KEY CHECK(id=1),
                enabled INTEGER NOT NULL DEFAULT 0 CHECK(enabled IN (0,1)),
                player_count INTEGER NOT NULL DEFAULT 4 CHECK(player_count >= 0),
                bot_count INTEGER NOT NULL DEFAULT 0 CHECK(bot_count >= 0),
                super_bot_count INTEGER NOT NULL DEFAULT 0 CHECK(super_bot_count >= 0),
                disruptor_bot_count INTEGER NOT NULL DEFAULT 0 CHECK(disruptor_bot_count >= 0),
                lease_owner TEXT,
                lease_phase TEXT,
                lease_expires_at TEXT,
                last_error TEXT,
                retry_not_before TEXT,
                last_action TEXT,
                updated_at TEXT NOT NULL
            );
            """
        )
        market_columns = {row["name"] for row in all_rows(conn, "PRAGMA table_info(market_config)")}
        if "min_loan" not in market_columns:
            conn.execute("ALTER TABLE market_config ADD COLUMN min_loan REAL NOT NULL DEFAULT 0")
        company_columns = {row["name"] for row in all_rows(conn, "PRAGMA table_info(companies)")}
        if "research_balance" not in company_columns:
            conn.execute("ALTER TABLE companies ADD COLUMN research_balance REAL NOT NULL DEFAULT 0")
        if "component_inventory" not in company_columns:
            conn.execute("ALTER TABLE companies ADD COLUMN component_inventory INTEGER NOT NULL DEFAULT 0")
        if "is_bot" not in company_columns:
            conn.execute("ALTER TABLE companies ADD COLUMN is_bot INTEGER NOT NULL DEFAULT 0")
        if "is_super_bot" not in company_columns:
            conn.execute("ALTER TABLE companies ADD COLUMN is_super_bot INTEGER NOT NULL DEFAULT 0")
        if "is_disruptor_bot" not in company_columns:
            conn.execute("ALTER TABLE companies ADD COLUMN is_disruptor_bot INTEGER NOT NULL DEFAULT 0")
        # The disruptor role is a specialised Super Bot.  Normalise imported
        # or partially migrated rows so every downstream `is_super_bot=1`
        # safety gate (drafting, finalisation and settlement) includes it.
        conn.execute(
            "UPDATE companies SET is_bot=1,is_super_bot=1 "
            "WHERE is_disruptor_bot=1"
        )
        if "bot_profile" not in company_columns:
            conn.execute("ALTER TABLE companies ADD COLUMN bot_profile INTEGER NOT NULL DEFAULT 0")
        runtime_columns = {
            row["name"] for row in all_rows(conn, "PRAGMA table_info(ai_training_runtime)")
        }
        if "disruptor_bot_count" not in runtime_columns:
            conn.execute(
                "ALTER TABLE ai_training_runtime ADD COLUMN disruptor_bot_count "
                "INTEGER NOT NULL DEFAULT 0 CHECK(disruptor_bot_count >= 0)"
            )
        decision_columns = {row["name"] for row in all_rows(conn, "PRAGMA table_info(decisions)")}
        if "is_draft" not in decision_columns:
            conn.execute("ALTER TABLE decisions ADD COLUMN is_draft INTEGER NOT NULL DEFAULT 0")
        if (one(conn, "SELECT 1 FROM settings WHERE key='cpi_ma_threshold_auto'") is None
                and one(conn, "SELECT 1 FROM settings WHERE key='cpi_ma_large_threshold'") is not None):
            started = any(one(conn, sql) for sql in (
                "SELECT 1 FROM rounds WHERE status<>'waiting' OR starts_at IS NOT NULL LIMIT 1",
                "SELECT 1 FROM decisions LIMIT 1", "SELECT 1 FROM results LIMIT 1"))
            legacy_default = get_setting(conn, "cpi_ma_large_threshold", 1300.0) == 1300.0
            set_setting(conn, "cpi_ma_threshold_auto", int(not started and legacy_default))
        for key, value in DEFAULT_SETTINGS.items():
            conn.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (key, str(value)))
        if get_setting(conn, "asset_accounting_basis", "", str) != "cash-v1":
            # Preserve every actual cash payment, stock count and decision.
            # Only correct the old inventory-inclusive asset/ranking fields,
            # including the JSON used by both downloadable and web reports.
            for result in all_rows(conn, "SELECT company_id,round_no,cash,debt,report_json FROM results"):
                cash = float(result["cash"])
                debt = float(result["debt"])
                report = json.loads(result["report_json"])
                metrics = report.setdefault("key_metrics", {})
                metrics.update(total_assets=cash, net_assets=cash - debt, inventory_book_value=0.0, asset_basis="cash")
                metrics.pop("product_inventory_book_value", None)
                metrics.pop("component_inventory_book_value", None)
                conn.execute(
                    "UPDATE results SET total_assets=?,net_assets=?,report_json=? WHERE company_id=? AND round_no=?",
                    (cash, cash - debt, json.dumps(report, ensure_ascii=False), result["company_id"], result["round_no"]),
                )
            set_setting(conn, "asset_accounting_basis", "cash-v1")
        count = one(conn, "SELECT COUNT(*) AS n FROM market_config")
        if count and int(count["n"]) == 0:
            conn.executemany(
                "INSERT INTO market_config(city,home_enabled,max_loan,min_loan,interest_rate,worker_initial_salary,"
                "engineer_initial_salary,component_material,product_material,component_storage,product_storage,"
                "population,penetration,initial_avg_price,max_price,transport_cost,worker_training_cost,engineer_training_cost) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                DEFAULT_MARKETS,
            )
        sync_auto_ma_threshold(conn)
        _seed_kds_presets(conn)
        count = one(conn, "SELECT COUNT(*) AS n FROM companies")
        if not LOCAL_BOT_ONLY and count and int(count["n"]) == 0:
            initial_cash = float(DEFAULT_SETTINGS["initial_cash"])
            for index in range(1, 5):
                conn.execute(
                    "INSERT INTO companies(code,name,password_hash,cash,created_at) VALUES(?,?,?,?,?)",
                    (f"C{index:02d}", f"待命名-C{index:02d}", hash_password("1234"), initial_cash, now_iso()),
                )
        count = one(conn, "SELECT COUNT(*) AS n FROM rounds")
        if count and int(count["n"]) == 0:
            conn.execute("INSERT INTO rounds(round_no,status) VALUES(1,'waiting')")
        conn.execute(
            "INSERT OR IGNORE INTO ai_training_runtime("
            "id,enabled,player_count,bot_count,super_bot_count,disruptor_bot_count,updated_at"
            ") SELECT 1,0,"
            "COALESCE(SUM(CASE WHEN is_bot=0 THEN 1 ELSE 0 END),0),"
            "COALESCE(SUM(CASE WHEN is_bot=1 AND is_super_bot=0 THEN 1 ELSE 0 END),0),"
            "COALESCE(SUM(CASE WHEN is_super_bot=1 AND is_disruptor_bot=0 THEN 1 ELSE 0 END),0),"
            "COALESCE(SUM(CASE WHEN is_disruptor_bot=1 THEN 1 ELSE 0 END),0),? FROM companies",
            (now_iso(),),
        )


def employee_count(conn: sqlite3.Connection, company_id: int, role: str) -> int:
    row = one(
        conn,
        "SELECT COALESCE(SUM(count),0) AS n FROM employee_cohorts WHERE company_id=? AND role=?",
        (company_id, role),
    )
    return int(row["n"] if row else 0)


def effective_employee_count(conn: sqlite3.Connection, company_id: int, role: str, round_no: int) -> float:
    total = 0.0
    for row in all_rows(
        conn,
        "SELECT count,hire_round FROM employee_cohorts WHERE company_id=? AND role=?",
        (company_id, role),
    ):
        experience = 1.10 if round_no - int(row["hire_round"]) >= 2 else 1.0
        total += int(row["count"]) * experience
    return total


def remove_employees(conn: sqlite3.Connection, company_id: int, role: str, count: int) -> None:
    remaining = max(0, int(count))
    cohorts = all_rows(
        conn,
        "SELECT id,count FROM employee_cohorts WHERE company_id=? AND role=? ORDER BY hire_round DESC,id DESC",
        (company_id, role),
    )
    for cohort in cohorts:
        if remaining <= 0:
            break
        take = min(remaining, int(cohort["count"]))
        left = int(cohort["count"]) - take
        if left:
            conn.execute("UPDATE employee_cohorts SET count=? WHERE id=?", (left, cohort["id"]))
        else:
            conn.execute("DELETE FROM employee_cohorts WHERE id=?", (cohort["id"],))
        remaining -= take


def setup_status(conn: sqlite3.Connection) -> dict[str, int | bool]:
    total_row = one(conn, "SELECT COUNT(*) AS n FROM companies")
    ready_row = one(
        conn,
        "SELECT COUNT(*) AS n FROM companies WHERE home_city IS NOT NULL AND setup_submitted_at IS NOT NULL",
    )
    total = int(total_row["n"] if total_row else 0)
    ready = int(ready_row["n"] if ready_row else 0)
    return {"total": total, "ready": ready, "all_ready": total > 0 and total == ready}


def submission_status(conn: sqlite3.Connection, round_no: int) -> dict[str, int | bool]:
    total_row = one(conn, "SELECT COUNT(*) AS n FROM companies")
    submitted_row = one(
        conn,
        "SELECT COUNT(*) AS n FROM decisions WHERE round_no=? AND submitted_at IS NOT NULL AND is_draft=0",
        (round_no,),
    )
    total = int(total_row["n"] if total_row else 0)
    submitted = int(submitted_row["n"] if submitted_row else 0)
    return {"total": total, "submitted": submitted, "all_submitted": total > 0 and total == submitted}


def current_round(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return one(
        conn,
        "SELECT * FROM rounds WHERE status IN ('waiting','open','paused') ORDER BY round_no DESC LIMIT 1",
    ) or one(conn, "SELECT * FROM rounds ORDER BY round_no DESC LIMIT 1")


def capture_round_snapshot(conn: sqlite3.Connection, round_no: int) -> None:
    """Store the exact mutable competition state before a round is settled."""
    company_columns = (
        "id,code,name,home_city,cash,debt,patents,research_balance,component_inventory,product_inventory,is_bot,is_super_bot,is_disruptor_bot,bot_profile,"
        "component_storage_capacity,product_storage_capacity,setup_submitted_at"
    )
    snapshot = {
        "companies": [dict(row) for row in all_rows(conn, f"SELECT {company_columns} FROM companies ORDER BY id")],
        "employee_cohorts": [
            dict(row)
            for row in all_rows(conn, "SELECT company_id,role,count,hire_round FROM employee_cohorts ORDER BY id")
        ],
        "agents": [dict(row) for row in all_rows(conn, "SELECT company_id,city,count FROM agents ORDER BY company_id,city")],
    }
    conn.execute(
        "INSERT INTO round_snapshots(round_no,snapshot_json,created_at) VALUES(?,?,?) "
        "ON CONFLICT(round_no) DO UPDATE SET snapshot_json=excluded.snapshot_json,created_at=excluded.created_at",
        (int(round_no), json.dumps(snapshot, ensure_ascii=False), now_iso()),
    )


def _reconstruct_pre_round_snapshot(conn: sqlite3.Connection, target_round: int) -> dict[str, Any]:
    """Best-effort migration path for rounds settled before snapshots existed."""
    companies: list[dict[str, Any]] = []
    cohorts: list[dict[str, Any]] = []
    agents: list[dict[str, Any]] = []
    initial_cash = float(get_setting(conn, "initial_cash", 15_000_000.0))
    company_rows = all_rows(conn, "SELECT * FROM companies ORDER BY id")
    for company_row in company_rows:
        company = dict(company_row)
        company_id = int(company["id"])
        previous_result = one(
            conn,
            "SELECT * FROM results WHERE company_id=? AND round_no>=1 AND round_no<? ORDER BY round_no DESC LIMIT 1",
            (company_id, target_round),
        )
        previous_report: dict[str, Any] = {}
        if previous_result is not None:
            previous_report = json.loads(previous_result["report_json"])
        opening_bonus = one(conn, "SELECT amount FROM round_bonuses WHERE company_id=? AND round_no=?",
                            (company_id, target_round))
        production = previous_report.get("production", {})
        research = previous_report.get("research", {})
        companies.append(
            {
                "id": company_id,
                "code": company["code"],
                "name": company["name"],
                "home_city": company["home_city"],
                "cash": (float(previous_result["cash"]) if previous_result is not None else initial_cash)
                + (float(opening_bonus["amount"]) if opening_bonus is not None else 0.0),
                "debt": float(previous_result["debt"]) if previous_result is not None else 0.0,
                "patents": int(research.get("patents_after", 0)) if previous_result is not None else 0,
                "research_balance": float(research.get("accumulated_after", 0)) if previous_result is not None else 0,
                "component_inventory": int(production.get("component_surplus", 0)),
                "product_inventory": int(previous_result["inventory"]) if previous_result is not None else 0,
                "is_bot": int(company.get("is_bot", 0)),
                "is_super_bot": int(company.get("is_super_bot", 0)),
                "is_disruptor_bot": int(company.get("is_disruptor_bot", 0)),
                "bot_profile": int(company.get("bot_profile", 0)),
                "component_storage_capacity": int(production.get("component_storage_after", 0)),
                "product_storage_capacity": int(production.get("product_storage_after", 0)),
                "setup_submitted_at": company["setup_submitted_at"],
            }
        )

        replayed: list[dict[str, Any]] = []
        for decision in all_rows(
            conn,
            "SELECT round_no,worker_delta,engineer_delta FROM decisions WHERE company_id=? AND round_no>=1 AND round_no<? "
            "AND round_no IN (SELECT round_no FROM results WHERE company_id=?) ORDER BY round_no",
            (company_id, target_round, company_id),
        ):
            for role, field in (("worker", "worker_delta"), ("engineer", "engineer_delta")):
                delta = int(decision[field] or 0)
                if delta > 0:
                    replayed.append({"company_id": company_id, "role": role, "count": delta, "hire_round": int(decision["round_no"])})
                elif delta < 0:
                    remaining = -delta
                    for cohort in sorted(
                        (item for item in replayed if item["role"] == role and item["count"] > 0),
                        key=lambda item: item["hire_round"],
                        reverse=True,
                    ):
                        removed = min(remaining, int(cohort["count"]))
                        cohort["count"] -= removed
                        remaining -= removed
                        if remaining <= 0:
                            break
        cohorts.extend(item for item in replayed if int(item["count"]) > 0)

        if previous_report:
            agents.extend(
                {
                    "company_id": company_id,
                    "city": item["city"],
                    "count": int(item.get("agents", 0)),
                }
                for item in previous_report.get("sales", [])
                if int(item.get("agents", 0)) > 0
            )
        elif company.get("home_city"):
            agents.append({"company_id": company_id, "city": company["home_city"], "count": 1})
    return {"companies": companies, "employee_cohorts": cohorts, "agents": agents}


def _restore_snapshot_state(conn: sqlite3.Connection, snapshot: dict[str, Any]) -> None:
    """Restore mutable team state without deleting historical reports."""
    conn.execute("DELETE FROM employee_cohorts")
    conn.execute("DELETE FROM agents")
    existing_company_ids = {int(row["id"]) for row in all_rows(conn, "SELECT id FROM companies")}
    existing_cities = {str(row["city"]) for row in all_rows(conn, "SELECT city FROM market_config")}
    company_fields = (
        "name=?,home_city=?,cash=?,debt=?,patents=?,research_balance=?,component_inventory=?,product_inventory=?,is_bot=?,is_super_bot=?,is_disruptor_bot=?,bot_profile=?,"
        "component_storage_capacity=?,product_storage_capacity=?,setup_submitted_at=?"
    )
    for company in snapshot.get("companies", []):
        company_id = int(company["id"])
        if company_id not in existing_company_ids:
            continue
        restored_home = company.get("home_city") if company.get("home_city") in existing_cities else None
        restored_disruptor = int(bool(company.get("is_disruptor_bot", 0)))
        restored_super = max(int(bool(company.get("is_super_bot", 0))), restored_disruptor)
        restored_bot = max(int(bool(company.get("is_bot", 0))), restored_super)
        conn.execute(
            f"UPDATE companies SET {company_fields} WHERE id=?",
            (
                company["name"], restored_home, float(company.get("cash", 0)),
                float(company.get("debt", 0)), int(company.get("patents", 0)),
                float(company.get("research_balance", 0)),
                int(company.get("component_inventory", 0)), int(company.get("product_inventory", 0)),
                restored_bot, restored_super, restored_disruptor,
                int(company.get("bot_profile", 0)), int(company.get("component_storage_capacity", 0)),
                int(company.get("product_storage_capacity", 0)),
                company.get("setup_submitted_at") if restored_home else None,
                company_id,
            ),
        )
    conn.executemany(
        "INSERT INTO employee_cohorts(company_id,role,count,hire_round) VALUES(?,?,?,?)",
        [
            (int(item["company_id"]), str(item["role"]), int(item["count"]), int(item["hire_round"]))
            for item in snapshot.get("employee_cohorts", [])
            if int(item.get("count", 0)) > 0 and int(item["company_id"]) in existing_company_ids
        ],
    )
    conn.executemany(
        "INSERT INTO agents(company_id,city,count) VALUES(?,?,?)",
        [
            (int(item["company_id"]), str(item["city"]), int(item["count"]))
            for item in snapshot.get("agents", [])
            if int(item.get("count", 0)) > 0
            and int(item["company_id"]) in existing_company_ids
            and str(item["city"]) in existing_cities
        ],
    )


def start_competition(conn: sqlite3.Connection, duration_minutes: int, use_test_round: bool) -> int:
    """Start either the optional -1 test round or official round one."""
    waiting = one(conn, "SELECT * FROM rounds WHERE round_no=1 AND status='waiting'")
    if waiting is None:
        raise ValueError("比赛已经开始，不能再次选择测试轮。")
    start = datetime.now(timezone.utc)
    end = start + timedelta(minutes=max(1, int(duration_minutes)))
    set_setting(conn, "test_round_enabled", int(bool(use_test_round)))
    set_setting(conn, "ordinary_bot_match_seed", secrets.token_hex(8))
    set_setting(conn, "final_results_release_round", 0)
    set_setting(conn, "ai_training_processing_round", 0)
    set_setting(conn, "ai_training_processing_started_at", "")
    set_setting(conn, "ai_training_last_collection_at", "")
    if use_test_round:
        conn.execute("DELETE FROM rounds WHERE round_no=1")
        conn.execute(
            "INSERT INTO rounds(round_no,status,starts_at,ends_at,settled_at) VALUES(-1,'open',?,?,NULL)",
            (start.isoformat(), end.isoformat()),
        )
        return -1
    conn.execute(
        "UPDATE rounds SET status='open',starts_at=?,ends_at=?,settled_at=NULL WHERE round_no=1",
        (start.isoformat(), end.isoformat()),
    )
    return 1


def prepare_first_round_after_test(conn: sqlite3.Connection, duration_minutes: int) -> int:
    """Discard test-round state effects while retaining its decisions and reports."""
    test_round = one(conn, "SELECT status FROM rounds WHERE round_no=-1")
    if test_round is None or test_round["status"] != "settled":
        raise ValueError("测试轮尚未结算。")
    snapshot_row = one(conn, "SELECT snapshot_json FROM round_snapshots WHERE round_no=-1")
    if snapshot_row is None:
        raise ValueError("找不到测试轮赛前快照，无法安全开始第一轮。")
    _restore_snapshot_state(conn, json.loads(snapshot_row["snapshot_json"]))
    conn.execute("DELETE FROM rounds WHERE round_no>=1")
    start = datetime.now(timezone.utc)
    end = start + timedelta(minutes=max(1, int(duration_minutes)))
    conn.execute(
        "INSERT INTO rounds(round_no,status,starts_at,ends_at,settled_at) VALUES(1,'open',?,?,NULL)",
        (start.isoformat(), end.isoformat()),
    )
    set_setting(conn, "ai_training_processing_round", 0)
    set_setting(conn, "ai_training_processing_started_at", "")
    set_setting(conn, "ai_training_last_collection_at", "")
    return 1


def open_next_round(
    conn: sqlite3.Connection,
    current_round_no: int,
    duration_minutes: int,
    bonuses: dict[int, float] | None = None,
) -> int:
    """Open the round after a settled official round and apply bonuses once.

    The helper is deliberately idempotent: if the next round already exists,
    it returns that round without paying bonuses a second time. Bot submission
    remains a caller responsibility so manual and AI controllers share the
    same authoritative round-opening primitive.
    """
    current_no = int(current_round_no)
    if current_no < 1:
        raise ValueError("测试轮结束后请使用测试轮恢复流程开启第一轮。")
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    current = one(conn, "SELECT status FROM rounds WHERE round_no=?", (current_no,))
    if current is None:
        raise ValueError("当前回合不存在。")
    if str(current["status"]) != "settled":
        raise ValueError("当前回合尚未结算，不能开启下一轮。")
    next_round = current_no + 1
    existing = one(conn, "SELECT status FROM rounds WHERE round_no=?", (next_round,))
    if existing is not None:
        if str(existing["status"]) not in ("open", "paused"):
            raise ValueError("下一轮已存在，但状态异常，未重复发放 Bonus。")
        return next_round

    clean_bonuses: dict[int, float] = {}
    for company_id, amount in (bonuses or {}).items():
        clean_amount = max(0.0, float(amount))
        if clean_amount <= 0:
            continue
        company = one(conn, "SELECT id FROM companies WHERE id=?", (int(company_id),))
        if company is None:
            raise ValueError(f"Bonus 对应的玩家 {company_id} 不存在。")
        clean_bonuses[int(company_id)] = clean_amount

    start = datetime.now(timezone.utc)
    end = start + timedelta(minutes=max(1, int(duration_minutes)))
    conn.execute(
        "INSERT INTO rounds(round_no,status,starts_at,ends_at,settled_at) "
        "VALUES(?,'open',?,?,NULL)",
        (next_round, start.isoformat(), end.isoformat()),
    )
    from .fluctuations import prepare_round
    prepare_round(conn, next_round)
    for company_id, amount in clean_bonuses.items():
        conn.execute("UPDATE companies SET cash=cash+? WHERE id=?", (amount, company_id))
        conn.execute(
            "INSERT INTO round_bonuses(company_id,round_no,amount,created_at) VALUES(?,?,?,?) "
            "ON CONFLICT(company_id,round_no) DO UPDATE SET "
            "amount=excluded.amount,created_at=excluded.created_at",
            (company_id, next_round, amount, now_iso()),
        )
    set_setting(conn, "final_results_release_round", 0)
    set_setting(conn, "ai_training_processing_round", 0)
    set_setting(conn, "ai_training_processing_started_at", "")
    set_setting(conn, "ai_training_last_collection_at", "")
    return next_round


def rollback_latest_settled_round(conn: sqlite3.Connection, duration_minutes: int = 30) -> int:
    """Undo the latest settlement and reopen that round for fresh submissions."""
    latest = one(conn, "SELECT MAX(round_no) AS round_no FROM results")
    if latest is None or latest["round_no"] is None:
        raise ValueError("还没有已结算回合，无法回退。")
    target_round = int(latest["round_no"])
    set_setting(conn, "final_results_release_round", 0)
    set_setting(conn, "ai_training_processing_round", 0)
    set_setting(conn, "ai_training_processing_started_at", "")
    set_setting(conn, "ai_training_last_collection_at", "")
    snapshot_row = one(conn, "SELECT snapshot_json FROM round_snapshots WHERE round_no=?", (target_round,))
    snapshot = json.loads(snapshot_row["snapshot_json"]) if snapshot_row else _reconstruct_pre_round_snapshot(conn, target_round)

    _restore_snapshot_state(conn, snapshot)

    conn.execute("DELETE FROM round_fluctuations WHERE round_no>?", (target_round,))
    conn.execute("UPDATE round_fluctuations SET revealed=0 WHERE round_no=?", (target_round,))
    conn.execute("DELETE FROM market_round_stats WHERE round_no>=?", (target_round,))
    conn.execute("DELETE FROM city_results WHERE round_no>=?", (target_round,))
    conn.execute("DELETE FROM results WHERE round_no>=?", (target_round,))
    conn.execute("DELETE FROM city_decisions WHERE round_no>?", (target_round,))
    conn.execute("DELETE FROM decisions WHERE round_no>?", (target_round,))
    conn.execute("UPDATE decisions SET submitted_at=NULL WHERE round_no=?", (target_round,))
    # Human decisions remain as editable drafts. Bot decisions must be removed:
    # the bot submitter deliberately skips an existing row, so merely clearing
    # submitted_at would leave every bot stuck as "not submitted" after rollback.
    conn.execute(
        "DELETE FROM city_decisions WHERE round_no=? AND company_id IN "
        "(SELECT id FROM companies WHERE is_bot=1)",
        (target_round,),
    )
    conn.execute(
        "DELETE FROM decisions WHERE round_no=? AND company_id IN "
        "(SELECT id FROM companies WHERE is_bot=1)",
        (target_round,),
    )
    conn.execute("DELETE FROM rounds WHERE round_no>=?", (target_round,))
    conn.execute("DELETE FROM round_snapshots WHERE round_no>=?", (target_round,))
    conn.execute("DELETE FROM round_bonuses WHERE round_no>?", (target_round,))
    start = datetime.now(timezone.utc)
    end = start + timedelta(minutes=max(1, int(duration_minutes)))
    conn.execute(
        "INSERT INTO rounds(round_no,status,starts_at,ends_at,settled_at) VALUES(?,'open',?,?,NULL)",
        (target_round, start.isoformat(), end.isoformat()),
    )
    return target_round


def reset_competition(conn: sqlite3.Connection) -> None:
    set_setting(conn, "final_results_release_round", 0)
    set_setting(conn, "ai_training_processing_round", 0)
    set_setting(conn, "ai_training_processing_started_at", "")
    set_setting(conn, "ai_training_last_collection_at", "")
    conn.execute(
        "UPDATE ai_training_runtime SET lease_owner=NULL,lease_phase=NULL,lease_expires_at=NULL,"
        "last_error=NULL,retry_not_before=NULL,last_action='reset_competition',updated_at=? WHERE id=1",
        (now_iso(),),
    )
    for table in ("round_fluctuations", "round_bonuses", "round_snapshots", "market_round_stats", "city_results", "results", "city_decisions", "decisions", "agents", "employee_cohorts", "rounds"):
        conn.execute(f"DELETE FROM {table}")
    initial_cash = get_setting(conn, "initial_cash", 15_000_000)
    conn.execute(
        "UPDATE companies SET is_bot=1,is_super_bot=1 "
        "WHERE is_disruptor_bot=1"
    )
    homes = [str(row["city"]) for row in all_rows(conn, "SELECT city FROM market_config WHERE home_enabled=1 ORDER BY city")]
    ranked_super_homes = ranked_bot_home_cities(conn)
    for company in all_rows(
        conn,
        "SELECT id,code,name,is_bot,is_super_bot,is_disruptor_bot,bot_profile "
        "FROM companies ORDER BY id",
    ):
        if bool(company["is_bot"]) and homes:
            home_pool = ranked_super_homes if bool(company["is_super_bot"]) and ranked_super_homes else homes
            # Only opening-output and unit-cost winners are eligible for SB.
            pool_size = len(home_pool)
            home = home_pool[int(company["bot_profile"] or 0) % pool_size]
            conn.execute(
                "UPDATE companies SET name=?,home_city=?,setup_submitted_at=?,cash=?,debt=0,patents=0,research_balance=0,"
                "component_inventory=0,product_inventory=0,component_storage_capacity=0,product_storage_capacity=0 WHERE id=?",
                (str(company["name"]), home, now_iso(), initial_cash, company["id"]),
            )
            conn.execute("INSERT INTO agents(company_id,city,count) VALUES(?,?,1)", (company["id"], home))
        else:
            conn.execute(
                "UPDATE companies SET name=?,home_city=NULL,setup_submitted_at=NULL,cash=?,debt=0,patents=0,research_balance=0,"
                "component_inventory=0,product_inventory=0,component_storage_capacity=0,product_storage_capacity=0 WHERE id=?",
                (f"待命名-{company['code']}", initial_cash, company["id"]),
            )
    set_setting(conn, "test_round_enabled", 0)
    conn.execute("INSERT INTO rounds(round_no,status) VALUES(1,'waiting')")


def ranked_bot_home_cities(conn: sqlite3.Connection) -> list[str]:
    """Opening-efficient homes: most fundable output and lowest factory cost.

    First-round credit is the home's full KDS amount. Market population is
    not a reason to assign a strong player to a more expensive factory.
    """
    from fractions import Fraction
    markets = [dict(row) for row in all_rows(conn,
        "SELECT * FROM market_config WHERE home_enabled=1 ORDER BY city")]
    if not markets:
        return []
    components = Fraction(str(get_setting(conn, "components_per_product", 7)))
    workers = (Fraction(str(get_setting(conn, "component_workers", 3)))
               * Fraction(str(get_setting(conn, "component_hours", 7))) * components / 504)
    engineers = (Fraction(str(get_setting(conn, "product_engineers", 4)))
                 * Fraction(str(get_setting(conn, "product_hours", 14))) / 504)
    products = math.lcm(workers.denominator, engineers.denominator)
    worker_count, engineer_count = int(workers*products), int(engineers*products)
    training = (worker_count*float(get_setting(conn,"worker_training_cost",0))
                + engineer_count*float(get_setting(conn,"engineer_training_cost",0)))
    cash = max(0.,float(get_setting(conn,"initial_cash",15_000_000)))
    scored = []
    for market in markets:
        group_cost = (worker_count*float(market["worker_initial_salary"])*3
            + engineer_count*float(market["engineer_initial_salary"])*3 + training
            + float(components)*products*(float(market["component_material"])+float(market["component_storage"]))
            + products*(float(market["product_material"])+float(market["product_storage"])))
        output = math.floor((cash+max(0.,float(market["max_loan"])))/max(.01,group_cost))*products
        scored.append((str(market["city"]), output, group_cost/products))
    most = min(scored,key=lambda row:(-row[1],row[2],row[0]))
    cheapest = min(scored,key=lambda row:(row[2],-row[1],row[0]))
    return list(dict.fromkeys((most[0],cheapest[0])))


def delete_company(conn: sqlite3.Connection, company_id: int) -> None:
    """Delete one team and all of its dependent competition data."""
    company = one(conn, "SELECT id FROM companies WHERE id=?", (company_id,))
    if company is None:
        raise ValueError("玩家不存在或已经被删除。")
    total = one(conn, "SELECT COUNT(*) AS n FROM companies")
    if total and int(total["n"]) <= 1:
        raise ValueError("至少需要保留一个玩家。")
    conn.execute("DELETE FROM companies WHERE id=?", (company_id,))


def delete_companies(conn: sqlite3.Connection, company_ids: list[int]) -> int:
    """Atomically delete multiple teams while keeping at least one team."""
    ids = sorted({int(company_id) for company_id in company_ids})
    if not ids:
        raise ValueError("请至少选择一个要删除的玩家或 Bot。")
    placeholders = ",".join("?" for _ in ids)
    existing = all_rows(conn, f"SELECT id FROM companies WHERE id IN ({placeholders})", tuple(ids))
    existing_ids = [int(row["id"]) for row in existing]
    if not existing_ids:
        raise ValueError("所选玩家不存在或已经被删除。")
    total = one(conn, "SELECT COUNT(*) AS n FROM companies")
    if total and int(total["n"]) - len(existing_ids) < 1:
        raise ValueError("至少需要保留一个玩家。")
    delete_placeholders = ",".join("?" for _ in existing_ids)
    conn.execute(f"DELETE FROM companies WHERE id IN ({delete_placeholders})", tuple(existing_ids))
    return len(existing_ids)


def delete_city(conn: sqlite3.Connection, city: str) -> None:
    """Delete one city and detach any team that used it as its home market."""
    market = one(conn, "SELECT city FROM market_config WHERE city=?", (city,))
    if market is None:
        raise ValueError("城市不存在或已经被删除。")
    total = one(conn, "SELECT COUNT(*) AS n FROM market_config")
    if total and int(total["n"]) <= 1:
        raise ValueError("至少需要保留一个城市。")
    conn.execute(
        "UPDATE companies SET home_city=NULL,setup_submitted_at=NULL WHERE home_city=?",
        (city,),
    )
    # Older databases created city_results without a city foreign key.
    conn.execute("DELETE FROM city_results WHERE city=?", (city,))
    conn.execute("DELETE FROM market_config WHERE city=?", (city,))


def database_bytes() -> bytes:
    if not DB_PATH.exists():
        return b""
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as handle:
            temp_path = Path(handle.name)
        source = sqlite3.connect(DB_PATH, timeout=30)
        destination = sqlite3.connect(temp_path)
        try:
            source.backup(destination)
            destination.commit()
        finally:
            destination.close()
            source.close()
        return temp_path.read_bytes()
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def restore_database_bytes(payload: bytes) -> None:
    if not payload:
        raise ValueError("备份文件为空。")
    required_tables = {"settings", "companies", "market_config", "rounds", "decisions", "results"}
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as handle:
            handle.write(payload)
            temp_path = Path(handle.name)
        source = sqlite3.connect(temp_path)
        try:
            integrity = source.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise ValueError("备份文件完整性检查失败。")
            tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not required_tables.issubset(tables):
                raise ValueError("文件不是本系统的完整数据库备份。")
            city_result_columns = {row[1] for row in source.execute("PRAGMA table_info(city_results)")}
            if not {"cpi_units", "breakdown_json"}.issubset(city_result_columns):
                raise ValueError("备份版本不兼容，请上传本 Streamlit 系统导出的备份。")
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            destination = sqlite3.connect(DB_PATH, timeout=30)
            try:
                source.backup(destination)
                destination.commit()
            finally:
                destination.close()
        finally:
            source.close()
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
    # Older backups remain valid; running the idempotent initializer adds any
    # tables introduced by newer versions without changing restored data.
    init_db()


# Spawned forecast workers import the application to resolve their task. They
# only calculate snapshots; initializing the shared database here would race
# with the application's active transaction and can exhaust the worker pool.
if multiprocessing.current_process().name == "MainProcess":
    init_db()
