import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EntryPointTests(unittest.TestCase):
    def test_module_help_is_available_from_repository_root(self):
        result = subprocess.run(
            [sys.executable, "-m", "src.main", "--help"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--data-path", result.stdout)
        self.assertIn("--output-dir", result.stdout)

    def test_script_runs_outside_repo_root_and_creates_nested_output_dir(self):
        with tempfile.TemporaryDirectory() as output_parent:
            with tempfile.TemporaryDirectory() as working_dir:
                output_dir = Path(output_parent) / "nested" / "figures"
                relative_output_dir = os.path.relpath(output_dir, PROJECT_ROOT)
                result = subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "src" / "main.py"),
                        "--data-path",
                        "data/raw/ai4i2020.csv",
                        "--output-dir",
                        relative_output_dir,
                        "--no-show",
                    ],
                    cwd=working_dir,
                    check=False,
                    capture_output=True,
                    text=True,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((output_dir / "machine_failure_distribution.png").is_file())
                self.assertTrue((output_dir / "model_metrics_comparison.png").is_file())
                self.assertRegex(
                    result.stdout,
                    r"Logistic Regression\s+82\.95\s+14\.36\s+80\.88\s+24\.39",
                )
                self.assertRegex(
                    result.stdout,
                    r"Decision Tree\s+97\.15\s+57\.97\s+58\.82\s+58\.39",
                )
                self.assertRegex(
                    result.stdout,
                    r"Random Forest\s+97\.55\s+63\.01\s+67\.65\s+65\.25",
                )


if __name__ == "__main__":
    unittest.main()
