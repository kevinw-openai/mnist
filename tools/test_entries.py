"""Exercise the entry workflow in a throwaway copy, without downloading MNIST."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class EntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tools = Path(__file__).resolve().parent
        (self.root / "tools").mkdir()
        for name in ("entries.py", "entry.md.in"):
            shutil.copyfile(tools / name, self.root / "tools" / name)
        self.readme = self.root / "README.md"
        self.readme.write_text("Header\n<!-- entries:start -->\n<!-- entries:end -->\nFooter\n")
        self.program = self.root / "demo.jelly"
        self.program.write_bytes(b"\xff\r\n")

    def cli(self, *args, ok=True):
        run = subprocess.run(
            [sys.executable, "tools/entries.py", *args],
            cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(run.returncode == 0, ok, run.stderr or run.stdout)

    def score(self, label, correct):
        path = self.root / f"entries/3-{label}/results/result.json"
        result = json.loads(path.read_text())
        result["test"].update(correct=correct, invalid=0)
        path.write_text(json.dumps(result))

    def test_drafts_and_equal_sizes(self):
        self.cli("new", self.program, "jelly")
        self.cli("index")
        self.assertNotIn("3-jelly", self.readme.read_text(encoding="utf-8"))
        self.score("jelly", 9500)
        self.cli("new", self.program, "jelly", ok=False)
        self.cli("new", self.program, "jelly-v2")
        self.score("jelly-v2", 9600)
        self.cli("check", ok=False)
        self.cli("index")
        self.cli("check")
        text = self.readme.read_text(encoding="utf-8")
        self.assertLess(text.index("96.00%"), text.index("95.00%"))
        self.assertTrue(text.startswith("Header\n") and text.endswith("\nFooter\n"))
        self.cli("index")
        self.assertEqual(self.readme.read_text(encoding="utf-8"), text)

    def test_invalid_counts_and_changed_program(self):
        self.cli("new", self.program, "../bad", ok=False)
        self.cli("new", self.program, "jelly")
        copy = self.root / "entries/3-jelly/demo.jelly"
        self.assertEqual(copy.read_bytes(), self.program.read_bytes())
        self.score("jelly", 10001)
        self.cli("index", ok=False)
        self.score("jelly", 9500)
        self.cli("index")
        copy.write_bytes(b"\xfe\r\n")
        self.cli("check", ok=False)
        self.cli("index", ok=False)


if __name__ == "__main__":
    unittest.main()
