import json
import tempfile
import unittest
from pathlib import Path

from scripts import build_phase4_release as release
from scripts.release_checksums import verify


class Phase4ReleaseTest(unittest.TestCase):
    def test_analysis_is_packaged_without_scanning_existing_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "phase4"
            original = source / "study" / "arm" / "original-run"
            original.mkdir(parents=True)
            (original / "nightly_run_summary.json").write_text("{}", encoding="utf-8")
            old = source / "release" / "runs" / "old-run"
            old.mkdir(parents=True)
            (old / "nightly_run_summary.json").write_text("not a raw run", encoding="utf-8")

            dest = root / "rebuilt"
            repo = Path(__file__).resolve().parents[1]
            counts = release.build_release(source, dest, repo_root=repo)
            self.assertEqual(counts["runs"], 1)
            self.assertEqual(counts["analysis_files"], len(release.ANALYSIS_FILES))
            self.assertTrue((dest / "analysis" / "review_exploratory_diagnostics.py").is_file())
            for name in release.ANALYSIS_FILES:
                self.assertEqual(
                    (dest / "analysis" / name).read_bytes(),
                    (repo / "scripts" / name).read_bytes(),
                )
            boundary = json.loads((dest / "RELEASE_BOUNDARY.json").read_bytes())
            self.assertEqual(boundary["counts"], counts)
            self.assertFalse((dest / "runs" / "old-run").exists())
            verify(dest)
            (dest / "analysis" / "confirmatory_inference.py").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256SUMS"):
                verify(dest)
