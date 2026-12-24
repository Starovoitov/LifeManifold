#!/usr/bin/env python3
"""Study 3 fixtures, technical check, gated confirmatory collection, and evidence audit."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pydantic

from scripts.deepseek_selector_api import CollectionPause, Proposal
from worldspace.nas201.descriptors import load_frozen_bin_edges
from worldspace.nas201.table import CompactNas201Table
from worldspace.selector_followup.collection import CollectionInfrastructureError, CollectionWriteError
from worldspace.selector_followup.study3 import (
    analysis,
    collection,
    prompt,
    replay,
    request,
    trajectory,
)
from worldspace.selector_followup.tasks import _NAS_EDGES, _NAS_TABLE_SHA256, _NasTask

NAS_DIR = ROOT / "artifacts/controlled_attribution/nas201"
STUB_PLANNED = tuple(range(306901, 306921))
STUB_RESERVES = tuple(range(306921, 306926))
SCENARIOS = ("baseline", "recovery", "exhausted", "pause")

# These are the already-frozen NAS inputs used by the prior search runner.
_GRID_SHA256 = "94ecb2ca2a0ebdd388549562de5ad85810bf5758824abb0da3003e7bd4069c73"
_METADATA_SHA256 = "c9c93aec7c9416adcc0505d961e936bad6fea2ac06b862a5551304df40d06c6a"


def _file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Study3NasTask(_NasTask):
    def evaluate(self, genotype):
        try:
            return super().evaluate(genotype)
        except RuntimeError as exc:
            raise CollectionInfrastructureError("Frozen NAS evaluation failed") from exc


def _load_nas(table_path: Path, grid_path: Path) -> tuple[_NasTask, dict[str, str]]:
    metadata_path = table_path.with_suffix(".meta.json")
    inputs = {
        "nas_table_sha256": _file_sha(table_path),
        "nas_grid_sha256": _file_sha(grid_path),
        "nas_metadata_sha256": _file_sha(metadata_path),
    }
    if tuple(inputs.values()) != (_NAS_TABLE_SHA256, _GRID_SHA256, _METADATA_SHA256):
        raise ValueError("the supplied NAS lookup, metadata or grid is not the frozen input")
    edges = load_frozen_bin_edges(grid_path)
    if edges != _NAS_EDGES:
        raise ValueError("NAS grid does not match the frozen binning")
    table = CompactNas201Table.from_jsonl(table_path, metadata_path)
    if (
        len(table) != edges.n_architectures
        or table.meta.source_sha256 != edges.source_sha256
        or table.meta.fitness_scale != "percent"
    ):
        raise ValueError("NAS table metadata does not match the frozen search contract")
    return _Study3NasTask(table, edges), inputs


def _stub_factory(scenario: str, attempt_limit: int | None = None):
    """Produce deterministic synthetic replies, without instantiating a client."""
    if scenario not in SCENARIOS:
        raise ValueError("unknown offline stub scenario")
    if attempt_limit is not None and attempt_limit < 1:
        raise ValueError("attempt limit must be positive")
    attempt_lock = Lock()
    issued = 0
    invalid_status, _, invalid_signature = request.decode('{"ops":["none"]}')

    def factory(seed: int, arm: analysis.Arm):
        step = 0

        def propose(task_name, parent, user_prompt, attempt_emit):
            nonlocal step, issued
            step += 1
            goal, history, selector = arm
            if (
                task_name != "nas"
                or user_prompt.count(prompt.EXPLICIT_GOAL) != goal
                or user_prompt.count(prompt.HISTORY_HEADER) != history
            ):
                raise ValueError("the stub was dispatched with the wrong prompt treatment")
            anchor = (goal, history, selector) == (0, 0, "U")
            pause = scenario == "pause" and seed == STUB_PLANNED[0] and anchor and step == 2
            abort = anchor and step == 3 and (
                (scenario == "recovery" and seed == STUB_PLANNED[0])
                or (scenario == "exhausted" and seed in STUB_PLANNED[:6])
            )
            fallback = scenario == "recovery" and seed == STUB_PLANNED[1] and anchor and step == 4
            candidate = None
            signature = None
            attempts = request.MAX_HTTP_ATTEMPTS if abort or fallback else 1
            if pause:
                status = "offline_pause"
            elif abort:
                status = "offline_no_completion"
            elif fallback:
                status, signature = invalid_status, invalid_signature
            else:
                ops = parent["ops"].copy()
                if step % 5:
                    edge = (seed + step + analysis.ARMS.index(arm)) % len(ops)
                    op = prompt.OPS.index(ops[edge])
                    ops[edge] = prompt.OPS[(op + 1 + (step - 1) % 4) % len(prompt.OPS)]
                status, candidate, signature = request.decode(json.dumps({"ops": ops}))
                if candidate is None:
                    raise ValueError("the stub generated an invalid test genotype")
            for attempt in range(1, attempts + 1):
                with attempt_lock:
                    if attempt_limit is not None and issued >= attempt_limit:
                        raise CollectionPause("Synthetic attempt limit reached")
                    issued += 1
                moment = datetime.now(timezone.utc).isoformat()
                attempt_emit({
                    "attempt": attempt,
                    "started_at_utc": moment,
                    "ended_at_utc": moment,
                    "transport": "offline_stub",
                    "http_status": None,
                    "schema_status": status,
                    "schema_valid": candidate is not None,
                    "model_response": not (abort or pause),
                    "usage_available": False,
                    "invalid_ops_sha256": signature,
                })
            if pause:
                raise CollectionPause("Synthetic model-release discrepancy")
            return Proposal(candidate, candidate, attempts, 0 if abort else attempts)

        return propose

    return factory


def _fixture_prompts():
    """Check all four prompt shapes at a range of histories, with no search."""
    candidates = tuple(itertools.islice(itertools.product(prompt.OPS, repeat=6), 220))
    for arm in analysis.ARMS:
        goal, history, _ = arm
        for size in (20, 48, 119, 219):
            user = prompt.render_user(
                candidates[0], candidates[:size], goal=bool(goal), history=bool(history)
            )
            if history:
                exposed = json.loads(user.partition(prompt.HISTORY_HEADER)[2])
                if exposed != [prompt.canonical_id(ops) for ops in candidates[:size]]:
                    raise ValueError("technical fixture has an incorrect history payload")
            elif prompt.HISTORY_HEADER in user:
                raise ValueError("technical fixture exposed withheld history")
            if user.count(prompt.EXPLICIT_GOAL) != goal:
                raise ValueError("technical fixture has an incorrect objective block")
            body = request.encode_payload(user)
            yield candidates[0], user, {
                "arm": arm, "prior_ids": size, "input_bytes": len(user.encode("utf-8")),
                "user_prompt_sha256": hashlib.sha256(user.encode("utf-8")).hexdigest(),
                "request_sha256": hashlib.sha256(body).hexdigest(),
            }


def _fixtures() -> dict:
    return {
        "mode": "offline_prompt_fixtures", "not_confirmatory_data": True,
        "fixtures": [row for _, _, row in _fixture_prompts()],
    }


def _source_hashes(*extra) -> dict[str, str]:
    source_paths = [
        Path(m.__file__) for m in (analysis, collection, prompt, replay, request, trajectory, *extra)
    ] + [
        Path(__file__),
        ROOT / "scripts/deepseek_selector_api.py",
        ROOT / "scripts/deepseek_selector_v4_behavior.py",
        ROOT / "scripts/probe_deepseek_selector.py",
        ROOT / "worldspace/selector_followup/collection.py",
        ROOT / "worldspace/selector_followup/search.py",
        ROOT / "worldspace/selector_followup/tasks.py",
        *sorted((ROOT / "worldspace/nas201").glob("*.py")),
    ]
    return {str(path.resolve().relative_to(ROOT)): _file_sha(path) for path in source_paths}


def _manifest(inputs: dict[str, str], scenario: str) -> dict:
    return {
        "mode": "offline_stub",
        "scenario": scenario,
        "not_confirmatory_data": True,
        "inputs": inputs,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pydantic": pydantic.__version__,
        "request": request.build_payload(""),
        "expected_provider_release": request.EXPECTED_RELEASE,
        "source_sha256": _source_hashes(),
    }


def _fixed_fixtures():
    from worldspace.selector_followup.study3 import technical

    return [
        technical.Fixture(row["arm"], row["prior_ids"], ops, user, row["request_sha256"])
        for ops, user, row in _fixture_prompts()
    ]


def _technical_check(output: Path, cap_usd: str) -> dict:
    from worldspace.selector_followup.study3 import budget, pricing, technical, transport

    return technical.run(
        output, _fixed_fixtures(), cap_usd, os.environ.get("DEEPSEEK_API_KEY", ""),
        {"source_sha256": _source_hashes(budget, pricing, technical, transport),
         "python": platform.python_version(), "expected_provider_release": request.EXPECTED_RELEASE,
         "request": request.build_payload("")},
    )


def _prepare_confirmatory(args, *, recovery=False):
    from worldspace.selector_followup.study3 import (
        budget, confirmatory, live_audit, pricing, readiness, technical, transport,
    )

    task, inputs = _load_nas(args.nas_table, args.nas_grid)
    modules = (budget, confirmatory, live_audit, pricing, readiness, technical, transport)
    if recovery:
        from worldspace.selector_followup.study3 import continuation

        modules += (continuation,)
    source = {
        "inputs": inputs,
        "source_sha256": _source_hashes(*modules),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pydantic": pydantic.__version__,
        "request": request.build_payload(""),
        "expected_provider_release": request.EXPECTED_RELEASE,
    }
    return task, confirmatory.prepare(
        root=ROOT, expected_commit=args.expected_commit, registration=args.registration,
        protocol=args.protocol, technical=args.technical_check, fixtures=_fixed_fixtures(), source=source,
    )


def _nas_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--nas-table", type=Path, default=NAS_DIR / "nas201_compact_cifar10_valid.jsonl")
    parser.add_argument("--nas-grid", type=Path, default=NAS_DIR / "nas201_bin_edges.json")


def _confirmatory_args(parser: argparse.ArgumentParser) -> None:
    _nas_args(parser)
    parser.add_argument("--expected-commit", required=True, help="Full clean Git revision approved for collection")
    parser.add_argument("--registration", type=Path, required=True,
                        help="Private JSON attestation: osf_id, registered_display, protocol_sha256")
    parser.add_argument("--protocol", type=Path, required=True, help="Protocol PDF matching the OSF attestation")
    parser.add_argument("--technical-check", type=Path, required=True, help="Separate sealed technical evidence")


def _continuation_args(parser: argparse.ArgumentParser) -> None:
    _confirmatory_args(parser)
    parser.add_argument("--prior", type=Path, required=True, help="Previous private stage with the sealed timeout")
    parser.add_argument("--prior-audit-sha256", required=True, help="Reviewed digest of its terminal audit-only report")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("fixtures", help="Render 32 offline prompt fixtures without search or model calls")
    stub = sub.add_parser("stub", help="Run the full offline matrix with synthetic responses")
    _nas_args(stub)
    stub.add_argument("--output", type=Path, required=True, help="Collection directory")
    stub.add_argument("--scenario", choices=SCENARIOS, default="baseline")
    stub.add_argument("--resume", action="store_true", help="Recover only at a verified journal boundary")
    stub.add_argument("--attempt-limit", type=int, help="Synthetic budget-pause fixture, not a money limit")
    audit = sub.add_parser("replay", help="Independently audit a collection; live evidence produces no outcomes")
    audit.add_argument("collection", type=Path)
    audit.add_argument("--audit-only", action="store_true", help="Do not compute outcome summaries even for stub data")
    technical = sub.add_parser("technical-check", help="Paid 32-slot compatibility check, not study collection")
    technical.add_argument("--output", type=Path, required=True, help="Fresh, private evidence directory")
    technical.add_argument("--cap-usd", required=True, help="Authorized maximum modeled USD spend")
    technical.add_argument("--allow-paid-api", action="store_true", help="Explicitly allow DeepSeek requests")
    preflight = sub.add_parser("preflight", help="Verify confirmatory inputs and Git revision without credentials or network")
    _confirmatory_args(preflight)
    live = sub.add_parser("collect", help="Run the authorized fixed 20-set confirmatory collection")
    _confirmatory_args(live)
    live.add_argument("--output", type=Path, required=True, help="Fresh, private evidence directory; no paid resume")
    live.add_argument("--cap-usd", required=True, help="Authorized maximum modeled USD spend")
    live.add_argument("--allow-confirmatory-api", action="store_true", help="Explicitly authorize DeepSeek study calls")
    recovery_check = sub.add_parser("continuation-preflight", help="Verify a sealed timeout for continuation offline")
    _continuation_args(recovery_check)
    recovery = sub.add_parser("continue", help="Continue past an audited timeout (max two) under the original cap")
    _continuation_args(recovery)
    recovery.add_argument("--output", type=Path, required=True, help="Fresh private output outside the original run")
    recovery.add_argument("--cap-usd", required=True, help="Confirm the unchanged cumulative cap")
    recovery.add_argument("--allow-confirmatory-api", action="store_true", help="Authorize new DeepSeek study requests")
    args = parser.parse_args(argv)
    try:
        if args.mode == "fixtures":
            report = _fixtures()
        elif args.mode == "replay":
            report = replay.replay(args.collection, audit_only=args.audit_only)
        elif args.mode == "technical-check":
            if not args.allow_paid_api:
                raise ValueError("The live technical check requires explicit --allow-paid-api")
            report = _technical_check(args.output, args.cap_usd)
        elif args.mode in {"preflight", "collect"}:
            if args.mode == "collect" and not args.allow_confirmatory_api:
                raise ValueError("Live collection requires explicit --allow-confirmatory-api")
            task, verified = _prepare_confirmatory(args)
            if args.mode == "preflight":
                report = {"status": "ready_offline", "preflight": verified}
            else:
                from worldspace.selector_followup.study3 import confirmatory

                report = confirmatory.run(
                    task, args.output, preflight=verified, cap_usd=args.cap_usd,
                    api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
                )
        elif args.mode in {"continuation-preflight", "continue"}:
            from decimal import Decimal

            from worldspace.selector_followup.study3 import confirmatory, continuation

            if args.mode == "continue" and (
                not args.allow_confirmatory_api or not confirmatory._valid_cap(args.cap_usd)
            ):
                raise ValueError("Live continuation requires explicit consent and the original cumulative cap")
            task, verified = _prepare_confirmatory(args, recovery=True)
            prepared = continuation.prepare(args.prior, preflight=verified, expected_audit_sha256=args.prior_audit_sha256)
            if args.mode == "continuation-preflight":
                report = prepared.report()
            else:
                if Decimal(args.cap_usd) != Decimal(prepared.report()["cap_usd"]):
                    raise ValueError("Continuation cannot change or reset the original cumulative cap")
                report = continuation.run(
                    task, args.output, prepared=prepared, api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
                )
        else:
            if args.resume and args.attempt_limit is not None:
                raise ValueError("a synthetic attempt-limited collection cannot be resumed")
            task, inputs = _load_nas(args.nas_table, args.nas_grid)
            manifest = _manifest(inputs, args.scenario)
            manifest["attempt_limit_fixture"] = args.attempt_limit
            report = collection.collect(
                task, args.output, _stub_factory(args.scenario, args.attempt_limit), planned=STUB_PLANNED,
                reserves=STUB_RESERVES, resume=args.resume,
                manifest=manifest,
            )
            report.update(mode="offline_stub", not_confirmatory_data=True)
    except (OSError, ValueError, CollectionWriteError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    expected = {"stub": "complete", "technical-check": "passed", "collect": "complete", "continue": "complete"}
    return int(args.mode in expected and report["status"] != expected[args.mode])


if __name__ == "__main__":
    sys.exit(main())
