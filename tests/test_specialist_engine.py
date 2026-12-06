import unittest
from unittest.mock import MagicMock, patch
from saber.specialist import LoopMonitor, SpecialistEngine


class DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "<think>\n" if enable_thinking else ""


class TestSpecialistEngine(unittest.TestCase):
    def test_loop_monitor_thresholds(self):
        m = LoopMonitor()
        self.assertEqual(m.on_tool_call(False), "CONTINUE")
        self.assertEqual(m.on_tool_call(False), "CONTINUE")
        self.assertEqual(m.on_tool_call(False), "STOP_QUERYING")

        m2 = LoopMonitor()
        for _ in range(LoopMonitor.MAX_TOTAL_TOOL_CALLS - 1):
            self.assertEqual(m2.on_tool_call(True), "CONTINUE")
        self.assertEqual(m2.on_tool_call(True), "FORCE_ANSWER")

        m3 = LoopMonitor()
        for _ in range(50):
            self.assertEqual(m3.on_tool_call(True, tool_name="CALC"), "CONTINUE")

    def test_extract_think_parts_handles_prompt_opened_think(self):
        thinking, ans = SpecialistEngine._extract_think_parts("step 1\n</think>\nFinal answer")
        self.assertEqual(thinking, "step 1")
        self.assertEqual(ans, "Final answer")

        thinking2, ans2 = SpecialistEngine._extract_think_parts("<think>step 1</think>Final answer")
        self.assertEqual(thinking2, "step 1")
        self.assertEqual(ans2, "Final answer")

    def test_partial_tool_tag_does_not_raise_unbound_local_error(self):
        engine = SpecialistEngine(use_4bit=False)
        engine.model = MagicMock()
        engine.tokenizer = DummyTokenizer()
        engine.backend = "mlx"

        with patch.object(engine, "_iter_backend_tokens", return_value=iter(["<<CALC: 2 + 2"])):
            out = engine.generate([{"role": "user", "content": "hi"}], quiet=True)
        self.assertEqual(out, "<<CALC: 2 + 2")

    def test_non_ui_hitl_does_not_deadlock(self):
        engine = SpecialistEngine(use_4bit=False)
        engine.model = MagicMock()
        engine.tokenizer = DummyTokenizer()
        engine.backend = "mlx"

        calls = iter([
            iter(["<<BASH: echo hi>>"]),
            iter(["Done after denial."]),
        ])
        with patch.object(engine, "_iter_backend_tokens", side_effect=lambda *a, **kw: next(calls)), \
             patch("sys.stdin") as mock_stdin:
            mock_stdin.isatty.return_value = False
            out = engine.generate([{"role": "user", "content": "run echo"}], quiet=True)
        self.assertIn("User denied permission", out)
        self.assertIn("Done after denial.", out)


if __name__ == "__main__":
    unittest.main()
