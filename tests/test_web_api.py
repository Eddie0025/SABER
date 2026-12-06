import io
import json
import unittest
from unittest.mock import MagicMock

import app


def _make_handler(method: str, path: str, body: dict = None):
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    handler = app.SaberWebHandler.__new__(app.SaberWebHandler)
    handler.path = path
    handler.command = method
    handler.request_version = "HTTP/1.1"
    handler.headers = {"Content-Length": str(len(raw_body))}
    handler.rfile = io.BytesIO(raw_body)
    handler.wfile = io.BytesIO()
    handler._headers_buffer = []
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()
    handler.send_error = MagicMock()
    return handler


class TestWebAPI(unittest.TestCase):
    def setUp(self):
        app.orchestrator_instance = None

    def test_get_status(self):
        handler = _make_handler("GET", "/api/status")
        handler.do_GET()
        handler.send_response.assert_called_with(200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertEqual(data["mode"], "simulation")
        self.assertIn("model_path", data)

    def test_get_settings(self):
        handler = _make_handler("GET", "/api/settings")
        handler.do_GET()
        handler.send_response.assert_called_with(200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertIn("temperature", data)
        self.assertIn("active_specialists", data)

    def test_post_chat_simulation_with_history(self):
        handler = _make_handler("POST", "/api/chat", {
            "query": "hello",
            "sentinel_mode": "1_sentinel",
            "history": [{"role": "user", "content": "previous"}],
        })
        handler.do_POST()
        handler.send_response.assert_called_with(200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertIn("response", data)
        self.assertIn("SABER", data["response"])

    def test_post_chat_live_populates_session_history(self):
        captured = {}

        class FakeOrch:
            def __init__(self):
                self.engine = MagicMock()
                self.engine.abort_flag = False

            def process_with_thinking(self, query, context, sentinel_mode, temperature=0.7, stream_callback=None):
                captured["history"] = context.get_history()
                stream_callback("ok")
                return "", "ok"

        app.orchestrator_instance = FakeOrch()
        try:
            handler = _make_handler("POST", "/api/chat", {
                "query": "follow up",
                "sentinel_mode": "bolt",
                "history": [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "first answer"},
                ],
            })
            handler.do_POST()
            handler.send_response.assert_called_with(200)
            self.assertEqual(
                captured["history"],
                [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "first answer"},
                ],
            )
        finally:
            app.orchestrator_instance = None


if __name__ == "__main__":
    unittest.main()
