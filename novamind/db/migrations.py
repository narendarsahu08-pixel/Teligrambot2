"""Versioned schema migrations.

Each migration is applied in one transaction together with its ``schema_version`` row, so a
crash can never leave a half-migrated database. Migrations only ever get appended to the list;
never edit an applied one - add a new version instead.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import List, Tuple

from novamind.db.client import Database, DatabaseError

logger = logging.getLogger(__name__)


class MigrationError(DatabaseError):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: Tuple[str, ...]


MIGRATIONS: Tuple[Migration, ...] = (
    Migration(
        1,
        "initial schema",
        (
            """CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                first_seen INTEGER NOT NULL,
                last_seen INTEGER NOT NULL,
                message_count INTEGER NOT NULL DEFAULT 0
            )""",
            """CREATE TABLE IF NOT EXISTS chat_settings (
                chat_id INTEGER PRIMARY KEY,
                model TEXT,
                updated_at INTEGER NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )""",
            "CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id)",
            "CREATE INDEX IF NOT EXISTS idx_messages_created ON messages(created_at)",
            """CREATE TABLE IF NOT EXISTS counters (
                name TEXT PRIMARY KEY,
                value INTEGER NOT NULL DEFAULT 0
            )""",
            """CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )""",
        ),
    ),
)

LATEST_VERSION = MIGRATIONS[-1].version

_CREATE_VERSION_TABLE = """CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at INTEGER NOT NULL
)"""


async def current_version(db: Database) -> int:
    """Highest applied schema version (0 when nothing has been applied yet)."""
    await db.execute(_CREATE_VERSION_TABLE)
    row = await db.fetchone("SELECT MAX(version) AS v FROM schema_version")
    return int(row["v"]) if row and row["v"] is not None else 0


async def migrate(db: Database) -> int:
    """Apply all pending migrations (idempotent). Returns the resulting schema version."""
    await db.execute(_CREATE_VERSION_TABLE)
    rows = await db.fetchall("SELECT version FROM schema_version")
    applied = {int(r["version"]) for r in rows}
    if applied and max(applied) > LATEST_VERSION:
        raise MigrationError(
            f"The database schema (v{max(applied)}) is newer than this bot (v{LATEST_VERSION}). "
            "Deploy the latest version of the bot."
        )
    for migration in MIGRATIONS:
        if migration.version in applied:
            continue
        statements: List[Tuple[str, tuple]] = [(sql, ()) for sql in migration.statements]
        statements.append(
            (
                "INSERT INTO schema_version(version, name, applied_at) VALUES(?, ?, ?)",
                (migration.version, migration.name, int(time.time())),
            )
        )
        await db.batch(statements)
        logger.info("Applied database migration v%d (%s)", migration.version, migration.name)
    return LATEST_VERSION
