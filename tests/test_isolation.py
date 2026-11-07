"""Per-chat / per-user data isolation and SQL-injection safety."""
import pathlib
import re
import unittest

from novamind.db.repo import Repository
from tests.helpers import make_repo


class IsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_histories_never_mix_between_chats(self):
        repo = make_repo()
        await repo.persist_exchange(1, 10, "alice secret", "reply to alice")
        await repo.persist_exchange(2, 20, "bob question", "reply to bob")
        repo.clear_caches()
        alice = await repo.get_history(1)
        bob = await repo.get_history(2)
        self.assertEqual([m["content"] for m in alice], ["alice secret", "reply to alice"])
        self.assertEqual([m["content"] for m in bob], ["bob question", "reply to bob"])
        self.assertFalse(any("bob" in m["content"] for m in alice))
        self.assertFalse(any("alice" in m["content"] for m in bob))

    async def test_clearing_one_chat_keeps_the_others(self):
        repo = make_repo()
        await repo.persist_exchange(1, 10, "a", "a")
        await repo.persist_exchange(2, 20, "b", "b")
        await repo.clear_history(1)
        repo.clear_caches()
        self.assertEqual(await repo.get_history(1), [])
        self.assertEqual(len(await repo.get_history(2)), 2)

    async def test_pruning_one_chat_does_not_touch_another(self):
        repo = make_repo(history_limit=2)
        await repo.persist_exchange(2, 20, "keep me", "keep me too")
        for i in range(5):
            await repo.persist_exchange(1, 10, f"q{i}", f"a{i}")
        repo.clear_caches()
        self.assertEqual([m["content"] for m in await repo.get_history(2)], ["keep me", "keep me too"])
        self.assertEqual(len(await repo.get_history(1)), 2)

    async def test_model_choice_is_per_chat(self):
        repo = make_repo()
        await repo.set_model(1, "openai/gpt-oss-20b")
        repo.clear_caches()
        self.assertEqual(await repo.get_model(1), "openai/gpt-oss-20b")
        self.assertIsNone(await repo.get_model(2))

    async def test_group_chat_ids_are_isolated_from_private_chats(self):
        repo = make_repo()
        await repo.persist_exchange(-100123456, 10, "group talk", "group reply")
        await repo.persist_exchange(10, 10, "private talk", "private reply")
        repo.clear_caches()
        self.assertEqual((await repo.get_history(10))[0]["content"], "private talk")
        self.assertEqual((await repo.get_history(-100123456))[0]["content"], "group talk")

    async def test_hostile_content_is_stored_verbatim_and_harmless(self):
        repo = make_repo()
        evil = "'); DROP TABLE messages; -- \" OR 1=1 --"
        await repo.persist_exchange(1, 10, evil, evil)
        await repo.persist_exchange(2, 20, "innocent", "innocent")
        repo.clear_caches()
        self.assertEqual((await repo.get_history(1))[0]["content"], evil)
        self.assertEqual(len(await repo.get_history(2)), 2)
        self.assertEqual((await repo.table_counts())["messages"], 4)

    async def test_large_telegram_ids_roundtrip(self):
        repo = make_repo()
        big = -1001234567890123
        await repo.persist_exchange(big, 9_000_000_000, "q", "a")
        repo.clear_caches()
        self.assertEqual(len(await repo.get_history(big)), 2)

    def test_repository_never_builds_sql_with_string_formatting(self):
        source = pathlib.Path(__file__).resolve().parents[1].joinpath("novamind/db/repo.py").read_text()
        offenders = re.findall(r'f"[^"\n]*\b(?:SELECT|INSERT|UPDATE|DELETE)\b', source)
        self.assertEqual(offenders, [])
        self.assertNotIn('" % ', source)
        self.assertNotIn(".format(", source)


if __name__ == "__main__":
    unittest.main()
