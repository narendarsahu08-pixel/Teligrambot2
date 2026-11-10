import unittest

from novamind.config import DEFAULT_MODEL, load_config, normalize_turso_url

BASE = {"TELEGRAM_BOT_TOKEN": "tok", "GROQ_API_KEY": "key"}


class NormalizeUrlTests(unittest.TestCase):
    def test_libsql_becomes_https(self):
        self.assertEqual(
            normalize_turso_url("libsql://my-db-user.turso.io/"), "https://my-db-user.turso.io"
        )

    def test_https_kept(self):
        self.assertEqual(normalize_turso_url("https://x.turso.io"), "https://x.turso.io")

    def test_plain_http_to_remote_host_refused(self):
        with self.assertRaises(ValueError):
            normalize_turso_url("http://x.turso.io")

    def test_http_to_localhost_allowed(self):
        self.assertEqual(normalize_turso_url("http://localhost:8080"), "http://localhost:8080")

    def test_garbage_rejected(self):
        for bad in ("", "my-db", "ftp://x.io"):
            with self.assertRaises(ValueError):
                normalize_turso_url(bad)


class LoadConfigTests(unittest.TestCase):
    def test_missing_telegram_token_is_fatal(self):
        cfg = load_config({})
        self.assertTrue(cfg.errors)

    def test_defaults(self):
        cfg = load_config(BASE)
        self.assertEqual(cfg.groq_model, DEFAULT_MODEL)
        self.assertIsNone(cfg.admin_id)
        self.assertFalse(cfg.uses_turso)
        self.assertEqual(cfg.backup_interval_hours, 24.0)
        self.assertEqual(cfg.log_level, "INFO")
        self.assertFalse(cfg.errors)

    def test_turso_configured(self):
        cfg = load_config({**BASE, "TURSO_DATABASE_URL": "libsql://a.turso.io", "TURSO_AUTH_TOKEN": "t0k3n-abcdef"})
        self.assertTrue(cfg.uses_turso)
        self.assertEqual(cfg.turso_url, "https://a.turso.io")

    def test_partial_turso_falls_back_with_warning(self):
        cfg = load_config({**BASE, "TURSO_DATABASE_URL": "libsql://a.turso.io"})
        self.assertFalse(cfg.uses_turso)
        self.assertTrue(any("TURSO" in w for w in cfg.warnings))

    def test_invalid_turso_url_falls_back(self):
        cfg = load_config({**BASE, "TURSO_DATABASE_URL": "nonsense", "TURSO_AUTH_TOKEN": "x"})
        self.assertFalse(cfg.uses_turso)
        self.assertIsNone(cfg.turso_token)

    def test_admin_id_parsing(self):
        self.assertEqual(load_config({**BASE, "ADMIN_ID": " 12345 "}).admin_id, 12345)
        for bad in ("abc", "-5", "0"):
            cfg = load_config({**BASE, "ADMIN_ID": bad})
            self.assertIsNone(cfg.admin_id)
            self.assertTrue(any("ADMIN_ID" in w for w in cfg.warnings))

    def test_numeric_options_and_bad_values(self):
        cfg = load_config({**BASE, "BACKUP_INTERVAL_HOURS": "6", "RETENTION_DAYS": "7", "PORT": "10000"})
        self.assertEqual((cfg.backup_interval_hours, cfg.retention_days, cfg.port), (6.0, 7, 10000))
        cfg = load_config({**BASE, "BACKUP_INTERVAL_HOURS": "soon", "RETENTION_DAYS": "-1"})
        self.assertEqual((cfg.backup_interval_hours, cfg.retention_days), (24.0, 30))

    def test_bad_log_level(self):
        cfg = load_config({**BASE, "LOG_LEVEL": "loud"})
        self.assertEqual(cfg.log_level, "INFO")

    def test_secrets_listed_for_redaction(self):
        cfg = load_config({**BASE, "TURSO_DATABASE_URL": "libsql://a.turso.io", "TURSO_AUTH_TOKEN": "abc12345"})
        self.assertEqual(set(cfg.secrets()), {"tok", "key", "abc12345"})


class SearchConfigTests(unittest.TestCase):
    def test_search_is_off_without_a_key(self):
        cfg = load_config(BASE)
        self.assertFalse(cfg.search_active)
        self.assertTrue(any("TAVILY_API_KEY" in w for w in cfg.warnings))

    def test_search_on_with_key_and_defaults(self):
        cfg = load_config({**BASE, "TAVILY_API_KEY": "tvly-abcdefgh12345"})
        self.assertTrue(cfg.search_active)
        self.assertEqual((cfg.search_max_results, cfg.search_monthly_budget, cfg.search_user_daily_limit), (5, 900, 20))
        self.assertEqual(cfg.search_router_model, "openai/gpt-oss-20b")
        self.assertIn("tvly-abcdefgh12345", cfg.secrets())

    def test_search_can_be_switched_off(self):
        for value in ("false", "0", "no", "OFF"):
            cfg = load_config({**BASE, "TAVILY_API_KEY": "tvly-abcdefgh12345", "SEARCH_ENABLED": value})
            self.assertFalse(cfg.search_active, value)

    def test_search_numbers_validated_and_capped(self):
        cfg = load_config({**BASE, "SEARCH_MAX_RESULTS": "50", "SEARCH_MONTHLY_BUDGET": "x", "SEARCH_USER_DAILY_LIMIT": "3"})
        self.assertEqual((cfg.search_max_results, cfg.search_monthly_budget, cfg.search_user_daily_limit), (10, 900, 3))

    def test_bad_flag_value_warns(self):
        cfg = load_config({**BASE, "SEARCH_ENABLED": "maybe"})
        self.assertTrue(cfg.search_enabled)
        self.assertTrue(any("SEARCH_ENABLED" in w for w in cfg.warnings))


if __name__ == "__main__":
    unittest.main()
