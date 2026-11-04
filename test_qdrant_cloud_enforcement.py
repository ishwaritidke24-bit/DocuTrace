import os
import unittest
from search_engine import (
    get_qdrant_client,
    is_explicit_development_mode,
    verify_qdrant_connection,
)
import search_engine

class TestQdrantCloudEnforcement(unittest.TestCase):
    def setUp(self):
        self._orig_env = dict(os.environ)
        # Reset cached client
        search_engine._qdrant_client = None

    def tearDown(self):
        search_engine._qdrant_client = None
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_production_fails_without_qdrant_credentials(self):
        os.environ["ENVIRONMENT"] = "production"
        os.environ.pop("QDRANT_URL", None)
        os.environ.pop("QDRANT_API_KEY", None)

        self.assertFalse(is_explicit_development_mode())
        with self.assertRaises(RuntimeError) as ctx:
            get_qdrant_client()
        self.assertIn("QDRANT_URL and QDRANT_API_KEY are required in production", str(ctx.exception))

    def test_render_environment_fails_without_credentials(self):
        os.environ["RENDER"] = "true"
        os.environ.pop("QDRANT_URL", None)
        os.environ.pop("QDRANT_API_KEY", None)

        self.assertFalse(is_explicit_development_mode())
        with self.assertRaises(RuntimeError) as ctx:
            get_qdrant_client()
        self.assertIn("QDRANT_URL and QDRANT_API_KEY are required in production", str(ctx.exception))

    def test_explicit_development_permits_embedded_qdrant(self):
        os.environ["ENVIRONMENT"] = "development"
        os.environ.pop("RENDER", None)
        os.environ.pop("QDRANT_URL", None)
        os.environ.pop("QDRANT_API_KEY", None)

        self.assertTrue(is_explicit_development_mode())
        cli = get_qdrant_client()
        self.assertIsNotNone(cli)
        status = verify_qdrant_connection(cli)
        self.assertEqual(status["status"], "connected")
        self.assertEqual(status["mode"], "local_embedded")

    def test_health_endpoints_do_not_leak_keys(self):
        os.environ["ENVIRONMENT"] = "development"
        os.environ["GEMINI_API_KEY"] = "super-secret-gemini-key-12345"
        os.environ["QDRANT_API_KEY"] = "super-secret-qdrant-key-67890"
        os.environ["QDRANT_URL"] = "https://user:pass@cluster.qdrant.io:6333"

        from main import health_check, liveness, readiness
        live_resp = liveness()
        if hasattr(live_resp, "send"):
            try:
                live_resp.send(None)
            except StopIteration as exc:
                live_resp = exc.value
        self.assertEqual(live_resp["status"], "alive")

        hc_resp = health_check()
        hc_str = str(hc_resp)
        self.assertNotIn("super-secret-gemini-key", hc_str)
        self.assertNotIn("super-secret-qdrant-key", hc_str)
        self.assertNotIn("user:pass", hc_str)
        self.assertEqual(hc_resp["qdrant"]["endpoint"], "https://cluster.qdrant.io:6333")

if __name__ == "__main__":
    unittest.main()
