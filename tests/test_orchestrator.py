import unittest
from unittest.mock import MagicMock
from saber.orchestrator import Orchestrator
from saber.context import SessionContext
from saber.config import DEFAULT_THINKING_MAX_TOKENS
from saber.meta_reasoner import MetaReasoner
from saber.coding.planner import CodingPlanner


class FakeEngine:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.domains_set = []
        self.current_domain = None
        self.sentinel = None

    def set_domain(self, domain):
        self.current_domain = domain
        self.domains_set.append(domain)

    def generate_bare(self, messages, max_new_tokens=256, temperature=0.7, quiet=False, stream_callback=None):
        self.calls.append(("bare", max_new_tokens, messages))
        resp = self.responses.pop(0) if self.responses else "reasoning"
        if stream_callback:
            stream_callback(resp)
        return resp

    def generate(self, messages, max_new_tokens=256, system_prompt=None, thinking_mode=False, **kwargs):
        self.calls.append(("generate", max_new_tokens, thinking_mode, system_prompt))
        return self.responses.pop(0) if self.responses else "ok"


class TestOrchestratorAndAgents(unittest.TestCase):
    def test_tier1_casual_in_process_and_thinking(self):
        engine = FakeEngine(["Hello there!", "Hi again!"])
        orch = Orchestrator(engine)
        ctx = SessionContext()

        res = orch.process("hello", ctx)
        self.assertEqual(res, "Hello there!")

        thinking, clean = orch.process_with_thinking("thanks", ctx, sentinel_mode="1_sentinel")
        self.assertEqual(thinking, "")
        self.assertEqual(clean, "Hi again!")

    def test_long_form_specialist_gets_extended_tokens_and_set_domain(self):
        engine = FakeEngine(["medical", "Detailed clinical answer"])
        orch = Orchestrator(engine)
        ctx = SessionContext()

        res = orch.process("Explain Liddle syndrome", ctx)
        self.assertIn("Detailed clinical answer", res)
        self.assertEqual(engine.current_domain, "medical")
        gen_call = [c for c in engine.calls if c[0] == "generate"][0]
        self.assertEqual(gen_call[1], DEFAULT_THINKING_MAX_TOKENS)

    def test_2_sentinel_runs_verification_pass(self):
        fake_sentinel = MagicMock()
        fake_sentinel.verify.return_value = ("GREEN_CHIT", "⚡ Verified by SABER Sentinel", "Evidence passage")
        engine = FakeEngine(["science", "Initial thought\n</think>\nFinal answer"])
        orch = Orchestrator(engine, sentinel=fake_sentinel)
        ctx = SessionContext()

        thinking, clean = orch.process_with_thinking("What is Newton's second law?", ctx, sentinel_mode="2_sentinel")
        self.assertEqual(clean, "Final answer")
        self.assertIn("Initial thought", thinking)
        self.assertIn("Pass 2: Sentinel Verification (GREEN_CHIT)", thinking)
        fake_sentinel.verify.assert_called_once_with("science", "Final answer")

    def test_meta_reasoner_and_planner_no_adapter_attribute_error(self):
        engine = FakeEngine(["resp1", "resp2", "synthesized"])
        mr = MetaReasoner(engine)
        out = mr.multi_specialist_query("Test query", ["science", "medical"])
        self.assertEqual(out, "synthesized")
        self.assertEqual(engine.domains_set, ["science", "medical"])

        engine2 = FakeEngine(["not json", "def foo(): pass"])
        planner = CodingPlanner(engine2)
        code_out = planner.process("Write foo")
        self.assertEqual(code_out, "def foo(): pass")
        self.assertEqual(engine2.domains_set, ["python"])


if __name__ == "__main__":
    unittest.main()
