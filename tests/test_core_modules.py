import os
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from saber.context import SessionContext
from saber.cot_maintainer import CoTMaintainer
from saber.coding.shared_memory import SharedMemory
from saber.coding.code_sentinel import CodeSentinel
from saber.tools.workspace import execute_bash, read_file, write_file
from saber.signal import QUERY_SIGNAL, TASK_SIGNAL, OUTPUT_SIGNAL
from saber.sentinel import SentinelVerifier


class TestCoreModules(unittest.TestCase):
    def test_session_context_trimming_and_metadata(self):
        ctx = SessionContext(max_turns=2)
        ctx.add_message("system", "sys")
        for i in range(6):
            ctx.add_message("user", f"u{i}")
            ctx.add_message("assistant", f"a{i}")
        hist = ctx.get_history()
        self.assertEqual(hist[0], {"role": "system", "content": "sys"})
        self.assertEqual(len(hist), 4)
        self.assertEqual(ctx.get_last_user_message(), "u5")
        ctx.set_metadata("last_domain", "science")
        self.assertEqual(ctx.get_metadata("last_domain"), "science")
        ctx.clear()
        self.assertEqual(len(ctx), 0)

    def test_cot_maintainer_lifecycle(self):
        cot = CoTMaintainer()
        cid = cot.begin_chain("science", "q_123")
        s1 = cot.add_step(cid, "IDENTIFY", "Find mass", confidence=0.9)
        self.assertEqual(s1, 1)
        summary = cot.read_summary(cid)
        self.assertIn("Find mass", summary)
        cot.conclude(cid, "Done")
        with self.assertRaises(RuntimeError):
            cot.add_step(cid, "ANALYZE", "After conclude")
        exported = cot.export_for_signal(cid)
        self.assertTrue(exported["is_concluded"])

    def test_shared_memory_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "mem.db")
            mem = SharedMemory(db_path=db_path)
            mem.set("task_1", {"lang": "python", "ok": True})
            self.assertEqual(mem.get("task_1"), {"lang": "python", "ok": True})
            mem.clear()
            self.assertEqual(mem.get("task_1"), {})

    def test_code_sentinel_verify_python(self):
        cs = CodeSentinel()
        passing = "```python\ndef add(a, b):\n    return a + b\n```\n```python\ndef test_add():\n    assert add(2, 3) == 5\ntest_add()\n```"
        res_ok = cs.verify_python(passing)
        self.assertEqual(res_ok["status"], "CONFIRMED")
        self.assertEqual(res_ok["tests_passed"], 1)

        failing = "```python\ndef add(a, b):\n    return a - b\n```\n```python\ndef test_add():\n    assert add(2, 3) == 5\ntest_add()\n```"
        res_fail = cs.verify_python(failing)
        self.assertEqual(res_fail["status"], "FLAG")

    def test_workspace_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            fpath = os.path.join(tmp, "sub", "hello.txt")
            w_res = write_file(fpath, "hello saber")
            self.assertTrue(w_res.startswith("Success:"))
            self.assertEqual(read_file(fpath), "hello saber")
            self.assertTrue(read_file(os.path.join(tmp, "missing.txt")).startswith("Error:"))
            b_res = execute_bash("echo saber_ok")
            self.assertEqual(b_res, "saber_ok")

    def test_signals_freeze_and_hash(self):
        q = QUERY_SIGNAL(signal_id="q_1", user_input="hi", is_casual_chat=True)
        h1 = q.freeze_and_hash()
        self.assertEqual(len(h1), 64)
        self.assertEqual(q.integrity_hash, h1)

        t = TASK_SIGNAL(signal_id="t_1", query_id="q_1", domain="science", requires_coding=False, context="hi")
        t.freeze_and_hash()
        self.assertEqual(len(t.integrity_hash), 64)

        o = OUTPUT_SIGNAL(signal_id="o_1", query_id="q_1", final_response="ok", footer="f")
        o.freeze_and_hash()
        self.assertEqual(len(o.integrity_hash), 64)

    def test_sentinel_verifier_kb_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "science_kb_v2.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE knowledge (id INTEGER PRIMARY KEY, passage TEXT, hit_count INTEGER DEFAULT 0, last_used TEXT)")
            conn.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY, embedding_blob BLOB)")
            emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            conn.execute("INSERT INTO knowledge (id, passage) VALUES (1, 'Newton second law states F equals ma.')")
            conn.execute("INSERT INTO embeddings (id, embedding_blob) VALUES (1, ?)", (emb.tobytes(),))
            conn.commit()
            conn.close()

            sv = SentinelVerifier()
            fake_embed = MagicMock()
            fake_embed.encode.return_value = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            sv.embed_model = fake_embed

            with patch("saber.sentinel.OFFLINE_KB_DIR", tmp):
                status, footer, passage = sv.verify("science", "Newton second law states F equals ma.")
            self.assertEqual(status, "GREEN_CHIT")
            self.assertIn("Newton second law", passage)


if __name__ == "__main__":
    unittest.main()
