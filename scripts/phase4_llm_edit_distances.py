"""Extract aggregate F-B LLM-only edit distances offline from the original runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_PHASE4 = _REPO / "artifacts" / "phase4"
_SEEDS = range(301001, 301021)
_FLOOR = 20
_HORIZON = 200
_LAST_SLOT = _FLOOR + _HORIZON
_N = len(_SEEDS) * _HORIZON
_MAX_REQUESTS_PER_SLOT = 3  # initial request and two emitter retries
_SOURCE_ARM = "A-const-uniform"
_REUSED_ARM = "B-llm"


@dataclass(frozen=True)
class _Task:
    domain: str
    short: str
    call_prefix: str
    stage: str
    max_distance: int
    repair: str

    def study(self, block: str) -> str:
        suffix = "selector-channel" if block == "A" else "generator"
        return f"confirmatory-{self.domain}-{suffix}"


_NAS = _Task("nas201", "nas", "nas201", "nas201_isolated", 6, "identity")
_SOKOBAN = _Task("pcg_sokoban", "pcg", "pcg", "pcg_isolated", 25, "structural_counts")
_TASKS = (_NAS, _SOKOBAN)


class ExtractionError(ValueError):
    """A fixed diagnostic safe to report without any private input details."""


def _require(condition, message: str) -> None:
    if not condition:
        raise ExtractionError(message)


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def _frozen_runs(root: Path, task: _Task, block: str) -> dict:
    arm = _SOURCE_ARM if block == "A" else _REUSED_ARM
    study = task.study(block)
    study_dir = root / study
    family = f"F-{block}-{task.short}"
    freeze = json.loads((study_dir / f"{family}_manifest_freeze.json").read_bytes())
    entries = freeze["runs"]
    _require(
        freeze["pre_inspection"] is True
        and freeze["study_id"] == study
        and freeze["family_id"] == family
        and len(entries) == freeze["n_runs"] == (4 if block == "A" else 3) * len(_SEEDS),
        "Unexpected frozen study metadata.",
    )
    runs = {}
    for entry in entries:
        if entry["arm_id"] != arm:
            continue
        seed, run_id = entry["seed"], entry["run_id"]
        _require(
            type(seed) is int
            and seed in _SEEDS
            and seed not in runs
            and re.fullmatch(r"[a-zA-Z0-9_.-]+", run_id) is not None
            and run_id.startswith(f"{study}__{arm}__seed-{seed}__")
            and entry.get("reused_from") == (None if block == "A" else _SOURCE_ARM),
            "Unexpected frozen arm membership or seed coverage.",
        )
        runs[seed] = (study_dir / "confirmatory" / task.domain / arm / run_id, entry)
    _require(runs.keys() == set(_SEEDS), "Incomplete frozen arm seed coverage.")
    return runs


def _summary(directory: Path, entry: dict, task: _Task, seed: int) -> dict:
    raw = (directory / "nightly_run_summary.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == entry["summary_sha256"],
             "A saved summary does not match the freeze.")
    summary = json.loads(raw)
    requirements = {
        "domain": task.domain,
        "seed": seed,
        "completed": True,
        "initial_archive_hash": entry["realized_archive_hash"],
        "generator": "llm",
        "target_selection": "uniform_frontier",
        "allocation": "static",
        "prompt_channel": "constant",
        "repair": task.repair,
        "floor_random": _FLOOR,
        "search_horizon": _HORIZON,
        "proposals": _LAST_SLOT,
        "evaluations": _LAST_SLOT,
        "valid_proposals": _LAST_SLOT,
        "llm_calls_attempted": _HORIZON,
        "llm_calls_completed": _HORIZON,
        "llm_calls_forfeited": 0,
        "fallbacks": 0,
    }
    _require(all(type(summary[k]) is type(v) and summary[k] == v for k, v in requirements.items())
             and summary.get("floor_genetic", 0) == 0,
             "A frozen run does not match the LLM-only treatment or counters.")
    return summary


def _check_traces(original: Path, copied: Path, summary: dict) -> None:
    trace = (original / "archive_trace.jsonl").read_bytes()
    _require(trace == (copied / "archive_trace.jsonl").read_bytes(),
             "A reused archive trace differs from its source.")
    rows = trace.splitlines()
    _require(len(rows) == _LAST_SLOT, "Unexpected number of archive trace rows.")
    for slot, line in enumerate(rows, start=1):
        row = json.loads(line)
        expected = min(summary["llm_calls_completed"], max(0, slot - _FLOOR))
        _require(
            (row["proposals"], row["evaluations"], row["llm_calls_completed"])
            == (slot, slot, expected),
            "Archive trace counters disagree with the LLM-only search slots.",
        )


def _accepted_pairs(rows, task: _Task, summary: dict, template: str, parse, render_parent):
    """Join emitter requests by (proposal slot, retry index), not file order."""
    prefix, suffix = template.split("{parent_json}")
    call_pattern = re.compile(rf"{task.call_prefix}-isolated-([1-9][0-9]{{1,2}})-([0-2])-[0-9a-f]{{8}}")
    by_slot: dict[int, dict[int, tuple]] = {}
    n_requests = 0
    for row in rows:
        call_id = row["call_id"]
        match = call_pattern.fullmatch(call_id)
        context = row["audit_context"]
        _require(match is not None and row["llm_call_log_schema"] == 2
                 and context["llm_call_id"] == call_id and context["stage"] == task.stage,
                 "An LLM call record does not match the frozen emitter.")
        slot, retry = map(int, match.groups())
        _require(_FLOOR < slot <= _LAST_SLOT, "An LLM call is outside the frozen search horizon.")
        requests = by_slot.setdefault(slot, {})
        _require(retry not in requests, "Duplicate request index in a search slot.")
        n_requests += 1

        messages = row["messages"]
        _require([m["role"] for m in messages] == ["system", "user"],
                 "Unexpected roles in a rendered prompt.")
        system, user = [m["content"] for m in messages]
        digest = hashlib.sha256(f"{system}\n---\n{template}".encode()).hexdigest()
        _require(digest == summary["prompt_template_sha256"]
                 and user.startswith(prefix) and user.endswith(suffix),
                 "A rendered prompt does not match the frozen template.")
        parent_json = user.removeprefix(prefix).removesuffix(suffix)
        try:
            parent = parse(parent_json)
        except ValueError:
            parent = None
        _require(parent is not None and render_parent(parent) == parent_json,
                 "A rendered prompt does not contain a canonical parent genotype.")

        ok, response = row["ok"], row["response_content"]
        _require((ok is True and isinstance(response, str) and response.strip())
                 or (ok is False and response is None),
                 "An LLM response does not match its recorded status.")
        child = None
        if ok:
            try:
                child = parse(response)
            except ValueError:
                # The native emitter retries a rejected response; it does not
                # treat provider success by itself as a completed LLM proposal.
                pass
        requests[retry] = (parent, child)

    # llm_http_calls counts emitter requests; the trace counts accepted slots.
    _require(n_requests == summary["llm_http_calls"] and len(by_slot) == _HORIZON,
             "The private request or search-slot count disagrees with the saved run.")
    for slot in range(_FLOOR + 1, _LAST_SLOT + 1):
        requests = by_slot[slot]
        _require(requests.keys() == set(range(len(requests))), "A retry sequence has missing requests.")
        parent, child = requests[len(requests) - 1]
        _require(child is not None and all(
            earlier_parent == parent and earlier_child is None
            for retry, (earlier_parent, earlier_child) in requests.items()
            if retry < len(requests) - 1
        ), "A search slot does not have exactly one accepted final response with a stable parent.")
        yield parent, child


def _task_report(root: Path, task: _Task) -> dict:
    if task == _NAS:
        from worldspace.nas201.llm_emitter import parse_nas201_response
        from worldspace.nas201.spec import hamming_ops

        parse, distance = parse_nas201_response, hamming_ops

        def render_parent(spec):
            return spec.canonical_json()
    else:
        from numpy.random import default_rng
        from worldspace.pcg.emitters import emit_random
        from worldspace.pcg.llm_emitter import parse_sokoban_response
        from worldspace.pcg.repair import apply_repair
        from worldspace.pcg.spec import SOKOBAN_V0, hamming_tiles

        parse, distance = parse_sokoban_response, hamming_tiles

        def render_parent(spec):
            return json.dumps({"grid": spec.to_nested_list()}, separators=(",", ":"))

    template = (_REPO / "prompts" / f"{task.domain}_llm_emitter_user.txt").read_text(encoding="utf-8")
    originals = _frozen_runs(root, task, "A")
    copies = _frozen_runs(root, task, "B")
    pre: Counter[int] = Counter()
    post: Counter[int] = Counter()
    n_requests = repair_tiles = 0
    for seed in _SEEDS:
        original, original_entry = originals[seed]
        copied, copied_entry = copies[seed]
        summary = _summary(original, original_entry, task, seed)
        copy_summary = _summary(copied, copied_entry, task, seed)
        _require(summary == copy_summary, "A reused summary differs from its source.")
        _check_traces(original, copied, summary)
        n_requests += summary["llm_http_calls"]
        search_repair_tiles = 0
        for parent, child in _accepted_pairs(
            _jsonl(original / "llm_call_log.jsonl"), task, summary, template, parse, render_parent
        ):
            pre[distance(parent, child)] += 1
            if task == _SOKOBAN:
                child, meta = apply_repair(child, task.repair)
                search_repair_tiles += meta["tiles_changed"]
            post[distance(parent, child)] += 1
        if task == _SOKOBAN:
            # Reproduce only the native floor's RNG and repair. Target
            # selection starts after the floor; evaluating it uses no runner RNG.
            rng = default_rng(seed)
            floor_tiles = sum(
                apply_repair(emit_random(SOKOBAN_V0, rng).spec, task.repair)[1]["tiles_changed"]
                for _ in range(_FLOOR)
            )
            _require(math.isclose(
                summary["mean_tiles_changed_by_repair"] * _LAST_SLOT,
                floor_tiles + search_repair_tiles, rel_tol=0, abs_tol=1e-8,
            ), "Reconstructed Sokoban repairs disagree with the frozen summary.")
            repair_tiles += search_repair_tiles

    _require(pre.total() == post.total() == _N, "Unexpected number of accepted responses.")
    return {
        "n_seeds": len(_SEEDS),
        "slots_per_seed": _HORIZON,
        "accepted_responses": _N,
        "logged_requests": n_requests,
        "fallbacks": 0,
        "mean_tiles_changed_by_repair_search_only": repair_tiles / _N if task == _SOKOBAN else None,
        "histogram": [
            {"distance": d, "pre_repair": pre[d], "post_repair": post[d]}
            for d in range(task.max_distance + 1)
        ],
    }


_HEADER = {"schema_version": 1, "family": "F-B", "arm": _REUSED_ARM, "reused_from": _SOURCE_ARM}


def _validate_report(report: dict) -> None:
    """Fail closed: only fixed labels, bounded aggregate numbers and null can leave."""
    message = "Result does not match the aggregate-only export schema."
    _require(report.keys() == _HEADER.keys() | {"tasks"} and all(
        type(report[key]) is type(value) and report[key] == value for key, value in _HEADER.items()
    ), message)
    _require(report["tasks"].keys() == {task.domain for task in _TASKS}, message)
    for task in _TASKS:
        result = report["tasks"][task.domain]
        fixed = {"n_seeds": len(_SEEDS), "slots_per_seed": _HORIZON, "accepted_responses": _N, "fallbacks": 0}
        _require(result.keys() == fixed.keys() | {
            "logged_requests", "histogram", "mean_tiles_changed_by_repair_search_only",
        } and all(type(result[key]) is int and result[key] == value for key, value in fixed.items()), message)
        requests = result["logged_requests"]
        _require(type(requests) is int and _N <= requests <= _N * _MAX_REQUESTS_PER_SLOT, message)
        mean = result["mean_tiles_changed_by_repair_search_only"]
        _require(mean is None if task == _NAS else type(mean) is float and 0 <= mean <= task.max_distance,
                 message)
        bins = result["histogram"]
        _require(type(bins) is list and len(bins) == task.max_distance + 1, message)
        for d, row in enumerate(bins):
            _require(row.keys() == {"distance", "pre_repair", "post_repair"}
                     and type(row["distance"]) is int and row["distance"] == d
                     and all(type(row[k]) is int and 0 <= row[k] <= _N for k in ("pre_repair", "post_repair"))
                     and (task != _NAS or row["pre_repair"] == row["post_repair"]), message)
        _require(all(sum(row[k] for row in bins) == _N for k in ("pre_repair", "post_repair")), message)


def extract_histograms(source: Path) -> dict:
    """Read the original Phase 4 root; return only the validated aggregate report."""
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    try:
        report = {**_HEADER, "tasks": {task.domain: _task_report(Path(source), task) for task in _TASKS}}
        _validate_report(report)
        return report
    except ExtractionError:
        raise
    except Exception:
        # Native parser and I/O exceptions can retain input text and paths.
        pass
    raise ExtractionError("Could not read or interpret the required frozen inputs.")


class _QuietArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid command line. Use --help for usage.\n")


def main(argv: list[str] | None = None) -> int:
    parser = _QuietArgumentParser(prog="phase4_llm_edit_distances", description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase4-root", type=Path, default=_DEFAULT_PHASE4, help="Original Phase 4 artifact root")
    parser.add_argument("--output", type=Path, help="Create a new aggregate JSON file instead of writing to stdout")
    args = parser.parse_args(argv)
    try:
        output = args.output
        if output is not None:
            output = output.parent.resolve(strict=True) / output.name
            _require(not any(
                output.is_relative_to((args.phase4_root / task.study(block)).resolve())
                for task in _TASKS for block in ("A", "B")
            ), "Output must be outside the frozen input studies.")
        body = json.dumps(extract_histograms(args.phase4_root), indent=2, allow_nan=False) + "\n"
        if output is None:
            sys.stdout.write(body)
            sys.stdout.flush()
        else:
            with output.open("x", encoding="utf-8") as handle:
                handle.write(body)
    except ExtractionError as error:
        sys.stderr.write(f"{error}\n")
        return 1
    except Exception:
        sys.stderr.write("Could not write the aggregate JSON.\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
