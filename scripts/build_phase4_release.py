"""Build the Phase 4 public release tree. Does not copy raw prompts or responses."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from worldspace.attribution.release_privacy import sanitize_llm_call_record

if __package__:
    from .release_checksums import MANIFEST, inventory
else:
    from release_checksums import MANIFEST, inventory

PUBLIC_RUN_FILES = (
    "run_manifest.json",
    "nightly_run_summary.json",
    "archive_trace.jsonl",
    "nas201_archive.jsonl",
    "pcg_archive.jsonl",
)
STUDY_FILES = (
    "job_plan.json",
    "design_matrix.json",
)
PROMPT_FILES = (
    "prompts/nas201_llm_emitter_system.txt",
    "prompts/nas201_llm_emitter_user.txt",
    "prompts/nas201_llm_emitter_live_user.txt",
    "prompts/pcg_sokoban_llm_emitter_system.txt",
    "prompts/pcg_sokoban_llm_emitter_user.txt",
    "prompts/pcg_sokoban_llm_emitter_live_user.txt",
)
ANALYSIS_FILES = (
    "confirmatory_descriptives.py",
    "confirmatory_inference.py",
    "archive_diagnostics.py",
    "review_trace_diagnostics.py",
    "review_exploratory_diagnostics.py",
    "_section8_bundle.py",
    "release_checksums.py",
    "reproduce_phase4.py",
    "requirements-archive.txt",
    "requirements-sokoban-replay.txt",
    "requirements-phase4-linux-py312.lock",
)
FORBIDDEN = ("response_content", "sk-", "Bearer ", "api_key")


def main() -> None:
    source = _ROOT / "artifacts" / "phase4"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=source / "release")
    parser.add_argument(
        "--include-edit-distances", action="store_true",
        help="Derive and include count-only F-B histograms from original private call records",
    )
    args = parser.parse_args()
    counts = build_release(
        source, args.output, repo_root=_ROOT, include_edit_distances=args.include_edit_distances
    )
    print(json.dumps(counts, sort_keys=True))


def build_release(
    source: Path, dest: Path, *, repo_root: Path, include_edit_distances: bool = False
) -> dict[str, int]:
    """Write a public copy of Phase 4 under ``dest``. Refuses private payloads."""
    if dest.exists():
        raise FileExistsError(f"release directory already exists: {dest}")
    edit_histograms = None
    if include_edit_distances:
        if __package__:
            from .phase4_llm_edit_distances import extract_histograms
        else:
            from phase4_llm_edit_distances import extract_histograms

        edit_histograms = json.dumps(extract_histograms(source), indent=2, sort_keys=True) + "\n"
        _refuse_private(edit_histograms, Path("llm-edit-distances.json"))
    dest.mkdir(parents=True)
    counts = {"runs": 0, "public_files": 0, "sanitized_calls": 0, "prompts": 0, "analysis_files": 0}

    def is_source_file(path: Path) -> bool:
        # A previous default release may coexist with the original snapshot.
        return not (_is_inside(path, source / "release") or _is_inside(path, dest))

    summaries = [
        path
        for path in source.rglob("nightly_run_summary.json")
        if is_source_file(path)
    ]
    for summary_path in summaries:
        run_dir = summary_path.parent
        target = dest / "runs" / run_dir.name
        target.mkdir(parents=True, exist_ok=True)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        template = summary.get("prompt_template_sha256")
        if not isinstance(template, str):
            template = None
        for name in PUBLIC_RUN_FILES:
            src = run_dir / name
            if src.is_file():
                _copy_public(src, target / name)
                counts["public_files"] += 1
        log_path = run_dir / "llm_call_log.jsonl"
        if log_path.is_file():
            written = _write_sanitized(log_path, target / "sanitized_llm_calls.jsonl", template)
            counts["sanitized_calls"] += written
        counts["runs"] += 1
    study_paths = [
        path
        for path in source.rglob("*")
        if path.is_file()
        and is_source_file(path)
        and (
            path.name in STUDY_FILES
            or path.name.endswith("_inspection.json")
            or path.name.endswith("_freeze.json")
        )
    ]
    for path in study_paths:
        target = dest / "studies" / path.parent.name / path.name
        _copy_public(path, target)
        counts["public_files"] += 1
    for name in (
        "PHASE4_REPORTING.md",
        "section8_reporting_bundle.json",
    ):
        src = source / name
        if src.is_file():
            _copy_public(src, dest / name)
            counts["public_files"] += 1
    prompt_rows = []
    for relative in PROMPT_FILES:
        src = repo_root / relative
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        target = dest / relative
        _copy_public(src, target)
        prompt_rows.append({"path": relative, "sha256": digest})
        counts["prompts"] += 1
    (dest / "prompt_sha256.json").write_text(
        json.dumps(prompt_rows, indent=2) + "\n",
        encoding="utf-8",
    )
    for name in ANALYSIS_FILES:
        _copy_public(repo_root / "scripts" / name, dest / "analysis" / name)
        counts["analysis_files"] += 1
    _copy_public(repo_root / "LICENSE", dest / "LICENSE-CODE")
    _copy_public(repo_root / "docs" / "PHASE4_REANALYSIS.md", dest / "REANALYSIS.md")
    note = {
        "protocol_section": "11",
        "public": [
            "run manifests",
            "nightly summaries",
            "archive genotypes and PCG grids",
            "proposal traces",
            "sanitized call metadata",
            "prompt template text",
            "analysis scripts and dependency pins",
        ],
        "private_omitted": [
            "llm_call_log.jsonl",
            "rendered messages",
            "response text",
            "api keys",
        ],
        "counts": counts,
    }
    if edit_histograms is not None:
        (dest / "llm-edit-distances.json").write_text(edit_histograms, encoding="utf-8")
        note["public"].append("aggregate F-B LLM edit-distance histograms (no genotypes)")
    (dest / "RELEASE_BOUNDARY.json").write_text(
        json.dumps(note, indent=2) + "\n",
        encoding="utf-8",
    )
    (dest / MANIFEST).write_text(inventory(dest), encoding="utf-8")
    return counts


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _write_sanitized(source: Path, dest: Path, template: str | None) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with source.open(encoding="utf-8") as handle, dest.open("w", encoding="utf-8") as out:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"call log row is not an object: {source}")
            sanitized = sanitize_llm_call_record(raw, prompt_template_sha256=template)
            text = json.dumps(sanitized, ensure_ascii=True, sort_keys=True)
            _refuse_private(text, source)
            out.write(text + "\n")
            written += 1
    return written


def _copy_public(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as handle, dest.open("w", encoding="utf-8") as out:
            for line in handle:
                _refuse_private(line, source)
                out.write(line)
        return
    text = source.read_text(encoding="utf-8")
    _refuse_private(text, source)
    dest.write_text(text, encoding="utf-8")


def _refuse_private(text: str, source: Path) -> None:
    for marker in FORBIDDEN:
        if marker in text:
            raise ValueError(f"{source} contains private marker {marker!r}")


if __name__ == "__main__":
    main()
