"""Migrations, repository operations, backups (local SQLite backend)."""
import asyncio
import gzip
import json
import unittest

from novamind.db import backup as backup_mod
from novamind.db.backup import (
    BackupError,
    TABLE_COLUMNS,
    backup_filename,
    backup_loop,
    create_backup_file,
    export_backup,
    parse_backup,
    restore_backup,
)
from novamind.db.client import DatabaseError, SqliteBackend, TransientDatabaseError
from novamind.db.migrations import LATEST_VERSION, MigrationError, current_version, migrate
from novamind.db.repo import Repository
from tests.helpers import CountingBackend, FakeClock, FlakyBackend, make_db, make_repo

MAX = 10_000_000


class MigrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_migrate_is_idempotent(self):
        db = make_db()
        self.assertEqual(await current_version(db), 0)
        self.assertEqual(await migrate(db), LATEST_VERSION)
        self.assertEqual(await migrate(db), LATEST_VERSION)
        rows = await db.fetchall("SELECT version FROM schema_version")
        self.assertEqual(len(rows), LATEST_VERSION)
        tables = {r["name"] for r in await db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"users", "chat_settings", "messages", "counters", "meta", "schema_version"} <= tables)

    async def test_refuses_a_schema_newer_than_the_bot(self):
        db = make_db()
        await migrate(db)
        await db.execute("INSERT INTO schema_version VALUES(?, 'future', 0)", (LATEST_VERSION + 5,))
        with self.assertRaises(MigrationError):
            await migrate(db)

    async def test_backup_columns_match_the_real_schema(self):
        db = make_db()
        await migrate(db)
        for table, columns in TABLE_COLUMNS.items():
            info = await db.fetchall(f"PRAGMA table_info({table})")
            self.assertEqual([r["name"] for r in info], list(columns), table)


class RepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_history_roundtrip_and_order(self):
        repo = make_repo()
        await repo.persist_exchange(1, 10, "hi", "hello")
        await repo.persist_exchange(1, 10, "how are you", "fine")
        fresh = Repository(repo._db)  # simulates a restart: empty cache
        self.assertEqual(
            await fresh.get_history(1),
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "how are you"},
                {"role": "assistant", "content": "fine"},
            ],
        )

    async def test_history_is_pruned_to_the_limit(self):
        repo = make_repo(history_limit=4)
        for i in range(5):
            await repo.persist_exchange(1, 10, f"q{i}", f"a{i}")
        rows = await repo._db.fetchall("SELECT content FROM messages WHERE chat_id = 1 ORDER BY id")
        self.assertEqual([r["content"] for r in rows], ["q3", "a3", "q4", "a4"])

    async def test_remember_exchange_updates_cache_without_io(self):
        backend = CountingBackend()
        repo = make_repo(make_db(backend), history_limit=4)
        await repo.ensure_ready()
        calls = backend.calls
        for i in range(3):
            repo.remember_exchange(1, f"q{i}", f"a{i}")
        history = await repo.get_history(1)
        self.assertEqual([m["content"] for m in history], ["q1", "a1", "q2", "a2"])
        self.assertEqual(backend.calls, calls)

    async def test_cache_avoids_database_reads(self):
        backend = CountingBackend()
        repo = make_repo(make_db(backend))
        await repo.persist_exchange(1, 10, "q", "a")
        await repo.get_history(1)
        calls = backend.calls
        await repo.get_history(1)
        await repo.get_history(1)
        self.assertEqual(backend.calls, calls)  # no further queries after the first load

    async def test_get_history_returns_copies(self):
        repo = make_repo()
        repo.remember_exchange(1, "q", "a")
        first = await repo.get_history(1)
        first[0]["content"] = "tampered"
        self.assertEqual((await repo.get_history(1))[0]["content"], "q")

    async def test_clear_history_removes_database_rows(self):
        repo = make_repo()
        await repo.persist_exchange(1, 10, "q", "a")
        await repo.clear_history(1)
        self.assertEqual(await repo.get_history(1), [])
        self.assertEqual((await repo.table_counts())["messages"], 0)

    async def test_clear_history_clears_cache_even_if_database_fails(self):
        backend = FlakyBackend()
        repo = make_repo(make_db(backend, attempts=1))
        await repo.persist_exchange(1, 10, "q", "a")
        backend.errors = [TransientDatabaseError("down")]
        with self.assertRaises(DatabaseError):
            await repo.clear_history(1)
        self.assertEqual(await repo.get_history(1), [])

    async def test_model_persists_across_restart(self):
        repo = make_repo()
        self.assertIsNone(await repo.get_model(5))
        await repo.set_model(5, "openai/gpt-oss-20b")
        fresh = Repository(repo._db)
        self.assertEqual(await fresh.get_model(5), "openai/gpt-oss-20b")

    async def test_counters_and_users(self):
        repo = make_repo()
        await repo.persist_exchange(1, 10, "q", "a")
        await repo.persist_exchange(1, 10, "q2", "a2")
        await repo.persist_exchange(2, 11, "q", "a")
        await repo.incr_counter("images")
        await repo.incr_counter("errors", 3)
        self.assertEqual(await repo.get_counters(), {"messages": 3, "images": 1, "errors": 3, "searches": 0})
        self.assertEqual(await repo.count_users(), 2)
        row = await repo._db.fetchone("SELECT message_count FROM users WHERE user_id = 10")
        self.assertEqual(row["message_count"], 2)
        await repo.touch_user(10)
        row = await repo._db.fetchone("SELECT message_count FROM users WHERE user_id = 10")
        self.assertEqual(row["message_count"], 2)

    async def test_unknown_counter_rejected(self):
        with self.assertRaises(ValueError):
            await make_repo().incr_counter("'; DROP TABLE users; --")

    async def test_meta_roundtrip(self):
        repo = make_repo()
        self.assertIsNone(await repo.get_meta("k"))
        await repo.set_meta("k", "1")
        await repo.set_meta("k", "2")
        self.assertEqual(await repo.get_meta("k"), "2")

    async def test_record_search_updates_counter_and_monthly_budget_atomically(self):
        repo = make_repo()
        self.assertEqual(await repo.get_meta_int("search_credits:2026-11"), 0)
        await repo.record_search("search_credits:2026-11")
        await repo.record_search("search_credits:2026-11")
        await repo.record_search("search_credits:2026-12")
        self.assertEqual(await repo.get_meta_int("search_credits:2026-11"), 2)
        self.assertEqual(await repo.get_meta_int("search_credits:2026-12"), 1)
        self.assertEqual((await repo.get_counters())["searches"], 3)

    async def test_get_meta_int_ignores_garbage(self):
        repo = make_repo()
        await repo.set_meta("x", "not a number")
        self.assertEqual(await repo.get_meta_int("x"), 0)

    async def test_retention_cleanup(self):
        clock = FakeClock(1_000_000)
        repo = make_repo(clock=clock)
        await repo.persist_exchange(1, 10, "old", "old")
        clock.advance(40 * 86400)
        await repo.persist_exchange(1, 10, "new", "new")
        removed = await repo.cleanup_old_messages(30)
        self.assertEqual(removed, 2)
        self.assertEqual([m["content"] for m in await repo.get_history(1)], ["new", "new"])
        self.assertEqual(await repo.cleanup_old_messages(0), 0)

    async def test_lru_cache_evicts_but_database_still_serves(self):
        repo = make_repo(max_cached_chats=2)
        for chat in (1, 2, 3):
            await repo.persist_exchange(chat, chat, f"q{chat}", f"a{chat}")
            repo.remember_exchange(chat, f"q{chat}", f"a{chat}")
        self.assertEqual(repo.cached_chats, 2)
        self.assertEqual((await repo.get_history(1))[0]["content"], "q1")  # reloaded from DB

    async def test_ensure_ready_recovers_after_startup_failure(self):
        backend = FlakyBackend([TransientDatabaseError("cold start")])
        repo = make_repo(make_db(backend, attempts=1))
        with self.assertRaises(DatabaseError):
            await repo.ensure_ready()
        await repo.ensure_ready()  # next call retries the migration and succeeds
        self.assertEqual(await repo.count_users(), 0)

    async def test_table_counts(self):
        repo = make_repo()
        await repo.persist_exchange(1, 10, "q", "a")
        self.assertEqual(await repo.table_counts(), {"users": 1, "chat_settings": 0, "messages": 2, "counters": 1})


class BackupTests(unittest.IsolatedAsyncioTestCase):
    async def _populated(self):
        repo = make_repo()
        await repo.persist_exchange(1, 10, "hello 😀", "world")
        await repo.persist_exchange(-1001, 11, "group q", "group a")
        await repo.set_model(1, "openai/gpt-oss-20b")
        await repo.incr_counter("images", 2)
        return repo

    async def test_export_restore_roundtrip(self):
        repo = await self._populated()
        data = await export_backup(repo._db)
        self.assertEqual(data[:2], b"\x1f\x8b")  # gzip

        target = make_repo()
        counts = await restore_backup(target._db, data, MAX)
        self.assertEqual(counts["messages"], 4)
        self.assertEqual(await target.get_history(1), await repo.get_history(1))
        self.assertEqual(await target.get_model(1), "openai/gpt-oss-20b")
        self.assertEqual(await target.get_counters(), await repo.get_counters())
        self.assertEqual(await target.count_users(), 2)

    async def test_restore_replaces_existing_data(self):
        repo = await self._populated()
        data = await export_backup(repo._db)
        await repo.persist_exchange(5, 99, "extra", "extra")
        await restore_backup(repo._db, data, MAX)
        self.assertEqual(await repo.count_users(), 2)
        self.assertEqual(await repo._db.fetchall("SELECT 1 FROM messages WHERE chat_id = 5"), [])

    async def test_restore_is_atomic(self):
        repo = await self._populated()
        good = json.loads(gzip.decompress(await export_backup(repo._db)))
        good["tables"]["users"].append(list(good["tables"]["users"][0]))  # duplicate primary key
        bad = gzip.compress(json.dumps(good).encode())
        before = await repo.table_counts()
        with self.assertRaises(DatabaseError):
            await restore_backup(repo._db, bad, MAX)
        self.assertEqual(await repo.table_counts(), before)  # rolled back, nothing lost

    async def test_backup_from_v2_1_still_restores_and_rebuilds_user_prefs(self):
        # A backup made by the previous release: schema v1, no user_ai_prefs table.
        old = {
            "format": "novamind-backup", "version": 1, "schema_version": 1, "created_at": 1,
            "columns": {t: list(c) for t, c in TABLE_COLUMNS.items() if t != "user_ai_prefs"},
            "tables": {
                "users": [[10, 1, 1, 2]],
                "chat_settings": [[10, "openai/gpt-oss-20b", 5], [-1001, "openai/gpt-oss-120b", 6], [20, None, 7]],
                "messages": [[1, 10, "user", "hi", 1], [2, 10, "assistant", "yo", 1]],
                "counters": [["messages", 1]],
            },
        }
        data = gzip.compress(json.dumps(old).encode())
        target = make_repo()
        counts = await restore_backup(target._db, data, MAX)
        self.assertEqual(counts["messages"], 2)
        self.assertNotIn("user_ai_prefs", counts)
        pref = await target.get_user_pref(10)
        self.assertEqual((pref.mode, pref.provider, pref.model_key, pref.fallback), ("model", "groq", "groq:openai/gpt-oss-20b", True))
        self.assertIsNone(await target.get_user_pref(-1001))  # group chats are not users
        self.assertIsNone(await target.get_user_pref(20))      # empty model: nothing to migrate

    async def test_new_backups_include_user_prefs_and_restore_them(self):
        from novamind.providers.types import UserPref
        repo = make_repo()
        await repo.set_user_pref(7, UserPref(mode="auto", fallback=False))
        data = await export_backup(repo._db)
        self.assertEqual(json.loads(gzip.decompress(data))["schema_version"], LATEST_VERSION)
        target = make_repo()
        await restore_backup(target._db, data, MAX)
        pref = await target.get_user_pref(7)
        self.assertEqual((pref.mode, pref.fallback), ("auto", False))

    async def test_backup_excludes_operational_provider_tables(self):
        repo = make_repo()
        await repo.record_provider_call("groq", "m", day_key="2026-11-11", month_key="2026-11", success=True, rate_limited=False, fallback=False)
        payload = json.loads(gzip.decompress(await export_backup(repo._db)))
        self.assertNotIn("provider_usage", payload["tables"])
        self.assertNotIn("provider_state", payload["tables"])

    async def test_plain_json_backup_is_accepted(self):
        repo = await self._populated()
        raw = gzip.decompress(await export_backup(repo._db))
        self.assertEqual(parse_backup(raw, MAX)["format"], "novamind-backup")

    async def test_create_backup_file(self):
        repo = await self._populated()
        filename, data, caption = await create_backup_file(repo._db)
        self.assertRegex(filename, r"^novamind-backup-\d{8}-\d{6}\.json\.gz$")
        self.assertIn("messages: 4", caption)

    def test_backup_filename_uses_utc(self):
        self.assertEqual(backup_filename(0), "novamind-backup-19700101-000000.json.gz")

    async def test_rejects_invalid_files(self):
        repo = await self._populated()
        good = json.loads(gzip.decompress(await export_backup(repo._db)))

        def mutate(fn):
            payload = json.loads(json.dumps(good))
            fn(payload)
            return json.dumps(payload).encode()

        cases = {
            "not json": b"hello",
            "bad gzip": b"\x1f\x8b not really gzip",
            "wrong format": mutate(lambda p: p.update(format="other")),
            "wrong version": mutate(lambda p: p.update(version=99)),
            "newer schema": mutate(lambda p: p.update(schema_version=LATEST_VERSION + 1)),
            "bool schema": mutate(lambda p: p.update(schema_version=True)),
            "column mismatch": mutate(lambda p: p["columns"].update(users=["x"])),
            "missing table": mutate(lambda p: p["tables"].pop("messages")),
            "short row": mutate(lambda p: p["tables"]["users"].append([1])),
            "bad type": mutate(lambda p: p["tables"]["users"].__setitem__(0, ["a", 1, 1, 1])),
            "bool as int": mutate(lambda p: p["tables"]["users"].__setitem__(0, [True, 1, 1, 1])),
            "bad role": mutate(lambda p: p["tables"]["messages"][0].__setitem__(2, "system")),
            "not a dict": b"[1, 2]",
        }
        for name, data in cases.items():
            with self.assertRaises(BackupError, msg=name):
                parse_backup(data, MAX)

    async def test_rejects_oversized_and_overfull_backups(self):
        repo = await self._populated()
        data = await export_backup(repo._db)
        with self.assertRaises(BackupError):
            parse_backup(data, 10)
        original = backup_mod.MAX_ROWS
        backup_mod.MAX_ROWS = 3
        try:
            with self.assertRaises(BackupError):
                parse_backup(data, MAX)
        finally:
            backup_mod.MAX_ROWS = original

    async def test_failed_restore_leaves_data_untouched(self):
        repo = await self._populated()
        before = await repo.table_counts()
        with self.assertRaises(BackupError):
            await restore_backup(repo._db, b"garbage", MAX)
        self.assertEqual(await repo.table_counts(), before)

    async def test_backup_loop_sends_once_and_records_time(self):
        repo = await self._populated()
        sent = []

        async def send(filename, data, caption):
            sent.append(filename)

        task = asyncio.create_task(
            backup_loop(repo, repo._db, 24, send, initial_delay=0, check_interval=0.01)
        )
        for _ in range(100):
            if sent:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # several more loop iterations: must NOT send again
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(sent), 1)
        self.assertIsNotNone(await repo.get_meta("last_backup_at"))

    async def test_backup_loop_survives_send_failures(self):
        repo = await self._populated()
        attempts = []

        async def send(filename, data, caption):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("telegram down")

        task = asyncio.create_task(
            backup_loop(repo, repo._db, 24, send, initial_delay=0, check_interval=0.01)
        )
        for _ in range(200):
            if len(attempts) >= 2:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertGreaterEqual(len(attempts), 2)  # failed once, retried, succeeded

    async def test_disabled_backup_loop_returns_immediately(self):
        await backup_loop(None, None, 0, None)


if __name__ == "__main__":
    unittest.main()
