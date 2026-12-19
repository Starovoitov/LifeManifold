"""Verify a Phase 4 release and run its reanalysis without LLM calls."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

# Running from the release must not create files inside the verified tree.
sys.dont_write_bytecode = True
if __package__:
    from .release_checksums import verify
else:
    from release_checksums import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for reanalysis outputs")
    parser.add_argument("--nas-grid", nargs=2, type=Path, metavar=("TABLE", "EDGES"),
                        help="Add the exact NAS ceiling to the generator/allocation figure")
    parser.add_argument("--sokoban-edges", type=Path, help="Also verify search-only Sokoban repair and playability")
    parser.add_argument("--runner-root", type=Path, help="LifeManifold checkout for Sokoban initialization replay")
    args = parser.parse_args()
    start = time.perf_counter()
    release = args.release.resolve(strict=True)
    output = args.output.resolve()
    if output.is_relative_to(release):
        parser.error("--output must be outside the frozen Phase 4 release")
    if (args.sokoban_edges is None) != (args.runner_root is None):
        parser.error("--sokoban-edges and --runner-root must be supplied together")
    inputs = [*(args.nas_grid or ()), *([args.sokoban_edges] if args.sokoban_edges else [])]
    for path in inputs:
        if not path.is_file():
            parser.error(f"not an input file: {path}")
    if args.runner_root and not (args.runner_root / "worldspace" / "pcg" / "runner.py").is_file():
        parser.error("--runner-root must contain the LifeManifold Sokoban runner")
    verify(release)
    output.mkdir()

    def run(script, *flags, report=None, env=None):
        command = [sys.executable, "-B", str(Path(__file__).with_name(script)), str(release), *map(str, flags)]
        if report is None:
            subprocess.run(command, env=env, check=True)
        else:
            with (output / report).open("w", encoding="utf-8") as handle:
                subprocess.run(command, stdout=handle, env=env, check=True)

    run("confirmatory_inference.py", report="inference.json")
    flags = ["--figure", output / "block-a-anytime.pdf",
             "--allocation-figure", output / "generator-allocation-anytime.pdf"]
    if args.nas_grid:
        flags.extend(["--nas-grid", *args.nas_grid])
    run("confirmatory_descriptives.py", *flags, report="descriptives.json")
    run("_section8_bundle.py", "--output", output / "resources.json")
    run("review_trace_diagnostics.py", report="review-trace-diagnostics.json")
    run("review_exploratory_diagnostics.py", "--figure", output / "registered-auc-differences.pdf",
        report="review-exploratory-diagnostics.json")
    flags = ["--output", output / "archive-diagnostics.json"]
    env = None
    if args.sokoban_edges:
        env = dict(os.environ, PYTHONPATH=str(args.runner_root.resolve()))
        flags.extend(["--sokoban-edges", args.sokoban_edges])
    run("archive_diagnostics.py", *flags, env=env)
    print(f"Verified analyses in {time.perf_counter() - start:.1f} s: {output}")


if __name__ == "__main__":
    main()
