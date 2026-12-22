"""Database backups.

A backup is a gzip-compressed JSON document with every row of the user-data tables. Backups are
sent to the admin's private chat on a schedule (and on demand with /backup). Restoring replaces
all data inside ONE transaction, so a bad file can never leave the database half-restored.

Table and column names come from the constants below, never from the backup file, so a crafted
file cannot inject SQL. Values are always sent as bound parameters.
"""
from __future__ import annotations

import asyncio
import gzip
import io
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Tuple

from novamind.db.client import Database, DatabaseError
from novamind.db.migrations import LATEST_VERSION, LEGACY_PREFS_SQL, current_version, migrate
from novamind.logging_setup import redact

logger = logging.getLogger(__name__)

BACKUP_FORMAT = "novamind-backup"
BACKUP_VERSION = 1
MAX_ROWS = 50_000
MAX_UNCOMPRESSED_BYTES = 100_000_000
CHECK_INTERVAL_SECONDS = 1800

# Order matters only for readability; there are no foreign keys between these tables.
TABLE_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "users": ("user_id", "first_seen", "last_seen", "message_count"),
    "chat_settings": ("chat_id", "model", "updated_at"),
    "messages": ("id", "chat_id", "role", "content", "created_at"),
    "counters": ("name", "value"),
    "user_ai_prefs": ("user_id", "mode", "provider", "model_key", "fallback", "updated_at"),
}

# Tables present in schema v1 backups (made by v2.1 and earlier). Provider usage/state tables are
# operational data and are intentionally NOT backed up.
LEGACY_TABLES = ("users", "chat_settings", "messages", "counters")

# Column kinds used for validation: int, str, str? (nullable), role.
_COLUMN_KINDS: Dict[str, Tuple[str, ...]] = {
    "users": ("int", "int", "int", "int"),
    "chat_settings": ("int", "str?", "int"),
    "messages": ("int", "int", "role", "str", "int"),
    "counters": ("str", "int"),
    "user_ai_prefs": ("int", "mode", "str?", "str?", "int", "int"),
}


class BackupError(Exception):
    """The backup file is invalid or cannot be used. The message is safe to show to the admin."""


def backup_filename(now: float = None) -> str:
    moment = datetime.fromtimestamp(time.time() if now is None else now, tz=timezone.utc)
    return moment.strftime("novamind-backup-%Y%m%d-%H%M%S.json.gz")


# --------------------------------------------------------------------------- export
async def export_backup(db: Database) -> bytes:
    """Dump all user-data tables into a gzip-compressed JSON document."""
    await migrate(db)
    version = await current_version(db)
    tables: Dict[str, List[List[Any]]] = {}
    for table, columns in TABLE_COLUMNS.items():
        # table/columns come from the constants above (never from user input).
        rows = await db.fetchall(f"SELECT {', '.join(columns)} FROM {table} ORDER BY 1")
        tables[table] = [[row[c] for c in columns] for row in rows]
    payload = {
        "format": BACKUP_FORMAT,
        "version": BACKUP_VERSION,
        "schema_version": version,
        "created_at": int(time.time()),
        "columns": {t: list(c) for t, c in TABLE_COLUMNS.items()},
        "tables": tables,
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw)


def summarize(payload: Dict[str, Any]) -> Dict[str, int]:
    return {table: len(rows) for table, rows in payload["tables"].items()}


async def create_backup_file(db: Database) -> Tuple[str, bytes, str]:
    """Return (filename, data, caption) ready to send."""
    data = await export_backup(db)
    payload = parse_backup(data, max_bytes=len(data) + 1)
    counts = summarize(payload)
    caption = (
        "NovaMind backup\n"
        f"users: {counts['users']}, chats with settings: {counts['chat_settings']}, "
        f"messages: {counts['messages']}\n"
        "Reply to this file with /restore to restore it."
    )
    return backup_filename(), data, caption


# --------------------------------------------------------------------------- parse / validate
def _check_value(kind: str, value: Any) -> bool:
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "str":
        return isinstance(value, str)
    if kind == "str?":
        return value is None or isinstance(value, str)
    if kind == "role":
        return value in ("user", "assistant")
    if kind == "mode":
        return value in ("default", "auto", "provider", "model")
    return False


def parse_backup(data: bytes, max_bytes: int) -> Dict[str, Any]:
    """Decode and strictly validate a backup file. Raises BackupError with a clear reason."""
    if len(data) > max_bytes:
        raise BackupError("The backup file is too large.")
    if data[:2] == b"\x1f\x8b":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as handle:
                raw = handle.read(MAX_UNCOMPRESSED_BYTES + 1)
        except (OSError, EOFError) as exc:
            raise BackupError("The file is not a valid gzip archive.") from exc
        if len(raw) > MAX_UNCOMPRESSED_BYTES:
            raise BackupError("The backup file is too large once decompressed.")
    else:
        raw = data
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise BackupError("The file is not a NovaMind backup (invalid JSON).") from exc

    if not isinstance(payload, dict) or payload.get("format") != BACKUP_FORMAT:
        raise BackupError("The file is not a NovaMind backup.")
    if payload.get("version") != BACKUP_VERSION:
        raise BackupError("Unsupported backup version.")
    schema_version = payload.get("schema_version")
    if not isinstance(schema_version, int) or isinstance(schema_version, bool):
        raise BackupError("The backup has no valid schema version.")
    if schema_version > LATEST_VERSION:
        raise BackupError("This backup was made by a newer bot version. Update the bot first.")

    columns = payload.get("columns")
    # v1 backups (from v2.1 and earlier) lack the per-user preference table; newer ones have all tables.
    required = list(TABLE_COLUMNS) if schema_version >= 2 else list(LEGACY_TABLES)
    if not isinstance(columns, dict) or set(columns) != set(required):
        raise BackupError("The backup's table layout does not match this bot version.")
    for table in required:
        if columns.get(table) != list(TABLE_COLUMNS[table]):
            raise BackupError("The backup's table layout does not match this bot version.")
    tables = payload.get("tables")
    if not isinstance(tables, dict) or set(tables) != set(required):
        raise BackupError("The backup is missing tables.")

    total = 0
    for table, rows in tables.items():
        if not isinstance(rows, list):
            raise BackupError(f"Table '{table}' is malformed.")
        kinds = _COLUMN_KINDS[table]
        for row in rows:
            if not isinstance(row, list) or len(row) != len(kinds):
                raise BackupError(f"A row in '{table}' has the wrong shape.")
            for kind, value in zip(kinds, row):
                if not _check_value(kind, value):
                    raise BackupError(f"A row in '{table}' contains an invalid value.")
        total += len(rows)
        if total > MAX_ROWS:
            raise BackupError(
                f"The backup has more than {MAX_ROWS} rows, which is too many to restore safely."
            )
    return payload


# --------------------------------------------------------------------------- restore
async def restore_backup(db: Database, data: bytes, max_bytes: int) -> Dict[str, int]:
    """Replace ALL stored data with the backup, atomically. Returns the restored row counts."""
    payload = parse_backup(data, max_bytes)
    await migrate(db)
    statements: List[Tuple[str, tuple]] = []
    for table in reversed(list(TABLE_COLUMNS)):
        statements.append((f"DELETE FROM {table}", ()))
    for table, columns in TABLE_COLUMNS.items():
        if table not in payload["tables"]:
            continue
        sql = (
            f"INSERT INTO {table} ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})"
        )
        for row in payload["tables"][table]:
            statements.append((sql, tuple(row)))
    if "user_ai_prefs" not in payload["tables"]:
        # Old (v1) backup: rebuild per-user model choices from the restored per-chat settings.
        statements.append((LEGACY_PREFS_SQL, ()))
    await db.batch(statements)
    counts = summarize(payload)
    logger.info("Backup restored: %s", counts)
    return counts


# --------------------------------------------------------------------------- scheduled backups
SendFunction = Callable[[str, bytes, str], Awaitable[None]]


async def backup_loop(
    repo: Any,
    db: Database,
    interval_hours: float,
    send: SendFunction,
    *,
    initial_delay: float = 60.0,
    check_interval: float = CHECK_INTERVAL_SECONDS,
) -> None:
    """Background task: send a backup whenever the last one is older than the interval.

    The time of the last backup is stored in the database (meta table), so Render restarts and
    sleeping do not reset the schedule.
    """
    if interval_hours <= 0:
        logger.info("Automatic backups are disabled (BACKUP_INTERVAL_HOURS=0).")
        return
    interval = interval_hours * 3600
    await asyncio.sleep(initial_delay)  # let the bot finish starting up
    while True:
        try:
            last = await repo.get_meta("last_backup_at")
            now = time.time()
            if last is None or now - float(last) >= interval:
                filename, data, caption = await create_backup_file(db)
                await send(filename, data, caption)
                await repo.set_meta("last_backup_at", str(int(now)))
                logger.info("Automatic backup sent (%d bytes).", len(data))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Automatic backup failed: %s: %s", type(exc).__name__, redact(str(exc)))
        await asyncio.sleep(check_interval)
