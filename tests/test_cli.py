import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class CliTest(unittest.TestCase):
    def run_cli(self, *args, stdin=None):
        return subprocess.run(
            [sys.executable, "-m", "tokenforge", *args],
            cwd=ROOT,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_train_encode_decode_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "merges.json"
            trained = self.run_cli(
                "train",
                "--corpus",
                "data/train.txt",
                "--vocab-size",
                "400",
                "--out",
                str(model),
            )
            self.assertEqual(trained.returncode, 0, trained.stderr)
            self.assertTrue(model.exists())

            text = "नमस्ते दुनिया, hello 2026"
            encoded = self.run_cli("encode", "--model", str(model), "--text", text)
            self.assertEqual(encoded.returncode, 0, encoded.stderr)
            ids = encoded.stdout.split()
            self.assertTrue(ids)

            decoded = self.run_cli("decode", "--model", str(model), "--ids", " ".join(ids))
            self.assertEqual(decoded.returncode, 0, decoded.stderr)
            self.assertEqual(decoded.stdout, text)

    def test_encode_reads_stdin(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "merges.json"
            self.run_cli("train", "--corpus", "data/train.txt", "--vocab-size", "300", "--out", str(model))
            encoded = self.run_cli("encode", "--model", str(model), stdin="hello")
            self.assertEqual(encoded.returncode, 0, encoded.stderr)
            self.assertGreater(len(encoded.stdout.split()), 0)

    def test_encode_json_and_show_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "merges.json"
            self.run_cli("train", "--corpus", "data/train.txt", "--vocab-size", "300", "--out", str(model))
            as_json = self.run_cli("encode", "--model", str(model), "--text", "hi there", "--json")
            self.assertEqual(as_json.returncode, 0, as_json.stderr)
            self.assertIn('"ids"', as_json.stdout)

            shown = self.run_cli("encode", "--model", str(model), "--text", "hi there", "--show-tokens")
            self.assertEqual(shown.returncode, 0, shown.stderr)
            expected = len(as_json.stdout.split('"ids": [')[1].split("]")[0].split(","))
            self.assertEqual(len(shown.stdout.strip().splitlines()), expected)

    def test_info_reports_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "merges.json"
            self.run_cli("train", "--corpus", "data/train.txt", "--vocab-size", "300", "--out", str(model))
            info = self.run_cli("info", "--model", str(model))
            self.assertEqual(info.returncode, 0, info.stderr)
            self.assertIn("vocab size", info.stdout)


if __name__ == "__main__":
    unittest.main()
