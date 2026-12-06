import os
import tempfile
import unittest
from unittest.mock import MagicMock

from saber.tools.fs_indexer import SystemTreeIndexer
from saber.tools.os_permissions import probe_os_access
from saber.specialist import SpecialistEngine


class TestSystemTreeAndAccessModes(unittest.TestCase):
    def test_tree_indexer_scans_directories_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "src"))
            with open(os.path.join(tmp, "README.md"), "w") as f:
                f.write("# SABER")
            with open(os.path.join(tmp, "src", "main.py"), "w") as f:
                f.write("print('ok')")

            indexer = SystemTreeIndexer(roots=[tmp], refresh_interval=10, max_depth=3)
            snap = indexer.scan_once()
            self.assertEqual(snap["total_files"], 2)
            self.assertGreaterEqual(snap["total_dirs"], 2)
            self.assertEqual(len(snap["roots"]), 1)
            root_names = [c["name"] for c in snap["roots"][0]["children"]]
            self.assertIn("src", root_names)
            self.assertIn("README.md", root_names)

    def test_three_access_modes_in_specialist_engine(self):
        engine = SpecialistEngine(use_4bit=False)
        cb = MagicMock()

        engine.set_access_mode("autonomous")
        self.assertEqual(engine._request_hitl_approval("WRITE", "/tmp/a.py", stream_callback=cb), "allow")
        self.assertEqual(engine._request_hitl_approval("READ", "/tmp/a.py", stream_callback=cb), "allow")
        cb.assert_not_called()

        engine.set_access_mode("restricted")
        self.assertEqual(engine._request_hitl_approval("READ", "/tmp/a.py", stream_callback=cb), "deny")
        self.assertEqual(engine._request_hitl_approval("WRITE", "/tmp/a.py", stream_callback=cb), "deny")
        cb.assert_not_called()

        engine.set_access_mode("hybrid")
        self.assertEqual(engine._request_hitl_approval("READ", "/tmp/a.py", stream_callback=cb), "allow")
        cb.assert_not_called()

    def test_probe_os_access_reports_granted_and_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = probe_os_access([tmp, os.path.join(tmp, "nonexistent")])
            self.assertIn(tmp, res["granted"])
            self.assertFalse(res["has_blocked"])


if __name__ == "__main__":
    unittest.main()
