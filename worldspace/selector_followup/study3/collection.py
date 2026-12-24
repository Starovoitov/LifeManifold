"""Offline-capable Study 3 runner and journal; the transport is injected.

The root manifest pins the schedule and optional caller provenance. Each seed
has a root claim (written before work) and an evidence directory. Arm JSONL is
synced row by row to ``*.partial`` then renamed; only ``receipt.json`` commits
the whole block and its sealed evidence. The derived ``collection_summary.json``
is not a commit marker, but once sealed it witnesses the terminal receipt chain.
Resume verifies the committed prefix and never retries a claimed block without
a valid receipt, even if its arm files appear complete.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

from scripts.deepseek_selector_api import CollectionPause
from worldspace.selector_followup.collection import CollectionInfrastructureError, CollectionWriteError
from worldspace.selector_followup.search import (
    INITIAL_PROPOSALS,
    Emit,
    Genotype,
    ProposalResult,
    Record,
    State,
    Task,
    TechnicalAbort,
    initialize,
)

from .analysis import ARMS, Arm
from .prompt import canonical_id
from .trajectory import run_trajectory

OFFSETS = (*range(8), *range(8), 0, 3, 5, 6)
RESERVE_OFFSETS = tuple(range(5))
ProposalCallback = Callable[[str, Genotype, str, Emit], ProposalResult]
ProposalFactory = Callable[[int, Arm], ProposalCallback]
_MANIFEST = "collection_manifest.json"
_SUMMARY = "collection_summary.json"
_RECEIPT = "receipt.json"
_INITIAL = "initialization.json"
_DISPATCH = "dispatch.json"
_SEALED_STATUSES = {"complete", "technical_abort", "paused"}
_ATTEMPT_BUDGET = 3


def _ops(genotype: Genotype) -> tuple[str, ...]:
    ops = genotype.get("ops")
    if set(genotype) != {"ops"} or not isinstance(ops, (list, tuple)):
        raise ValueError("expected a NAS genotype with only an ops array")
    result = tuple(ops)
    canonical_id(result)
    return result


def _json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _object(data: bytes) -> Record:
    value = json.loads(data)
    if not isinstance(value, dict) or _json(value) != data:
        raise ValueError("not a canonical journal object")
    return value


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _persist(path: Path, data: bytes = b"", *, append: bool = False) -> None:
    try:
        with path.open("ab" if append else "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if not append:
            _sync_dir(path.parent)
    except OSError as exc:
        raise CollectionWriteError(f"Evidence write failed ({type(exc).__name__})") from None


def _seal(staging: Path, final: Path) -> None:
    try:
        os.replace(staging, final)
        _sync_dir(final.parent)
    except OSError as exc:
        raise CollectionWriteError(f"Evidence seal failed ({type(exc).__name__})") from None


def _atomic(path: Path, record: Record, *, derived: bool = False) -> None:
    staging = path.with_name(path.name + ".partial")
    if derived:
        # A stale summary is disposable; block evidence is never overwritten.
        staging.unlink(missing_ok=True)
    _persist(staging, _json(record))
    _seal(staging, path)


@contextmanager
def _claim(output: Path, resume: bool):
    if not resume:
        output.mkdir(mode=0o700)
        _sync_dir(output.parent)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                raise
            raise FileExistsError("Study 3 collection output is already locked") from None
        yield
    finally:
        os.close(fd)


def _label(arm: Arm) -> str:
    return f"G{arm[0]}H{arm[1]}{arm[2]}"


def _log_names(label: str) -> tuple[str, str]:
    return f"{label}.attempts.jsonl", f"{label}.proposals.jsonl"


class _Uncertain(RuntimeError):
    """The callback receipts do not verify its reported outcome."""


class _PeerStopped(Exception):
    """The batch has paused or lost the ability to commit evidence safely."""


class _ArmFiles:
    def __init__(self, path: Path, task: str, seed: int, arm: Arm):
        self.seed, self.task, self.arm = seed, task, arm
        self.attempts, self.proposals = (path / name for name in _log_names(_label(arm)))
        self.flight: int | None = None
        self.tries = self.responses = self.finished = 0
        self.valid_attempt: int | None = None
        self.verified_no_response: int | None = None
        self.request_result: Record | None = None
        self.fault: Exception | None = None
        for log in (self.attempts, self.proposals):
            _persist(self._staging(log))

    @staticmethod
    def _staging(path: Path) -> Path:
        return path.with_name(path.name + ".partial")

    def emit(self, row: Record) -> None:
        if self.fault is not None:
            raise self.fault
        try:
            self._emit(row)
        except Exception as exc:
            # A callback may catch an emitter error. It cannot certify the slot
            # by continuing or reporting a different outcome after that error.
            self.fault = exc
            raise

    def _emit(self, row: Record) -> None:
        event, step = row["event"], row["step"]
        log = self.attempts if event in {"proposal_started", "attempt"} else self.proposals
        _persist(self._staging(log), _json({
            **row, "task": self.task, "seed": self.seed, "arm": list(self.arm),
        }), append=True)
        if event == "proposal_started":
            if self.flight is not None or step != self.finished + 1:
                raise _Uncertain("nonserial proposal start")
            self.flight, self.tries, self.responses = step, 0, 0
            self.valid_attempt = None
            self.request_result = None
        elif event == "attempt":
            self.tries += 1
            if (self.flight != step or not 1 <= self.tries <= _ATTEMPT_BUDGET
                    or self.valid_attempt is not None or type(row.get("attempt")) is not int
                    or row["attempt"] != self.tries or type(row.get("model_response")) is not bool
                    or type(row.get("schema_valid")) is not bool
                    or (row["schema_valid"] and not row["model_response"])):
                raise _Uncertain("invalid attempt receipt")
            self.responses += row["model_response"]
            if row["schema_valid"]:
                self.valid_attempt = self.tries
        elif row["phase"] == "search":
            if (self.flight != step or not self.tries or row["attempts"] != self.tries
                    or row["model_responses"] != self.responses):
                raise _Uncertain("proposal result does not reconcile with attempt receipts")
            self.flight, self.finished = None, step
            self.request_result = None
            if row["status"] == "technical_abort" and self.responses == 0 and self.tries == _ATTEMPT_BUDGET:
                self.verified_no_response = step

    def verify_result(self, result: ProposalResult) -> None:
        """Check evidence before the worker can evaluate a returned candidate."""
        if self.fault is not None:
            raise self.fault
        if (self.flight is None or not 1 <= self.tries <= _ATTEMPT_BUDGET
                or type(result.attempts) is not int or result.attempts != self.tries
                or type(result.model_responses) is not int or result.model_responses != self.responses):
            raise _Uncertain("proposal result does not reconcile with attempt receipts")
        if result.candidate is None:
            if self.valid_attempt is not None or self.tries != _ATTEMPT_BUDGET:
                raise _Uncertain("missing proposal before the attempt budget was exhausted")
        elif self.valid_attempt != self.tries:
            raise _Uncertain("accepted proposal lacks a final schema-valid attempt")
        self.request_result = {
            "attempts": self.tries, "model_responses": self.responses,
            "accepted": result.candidate is not None,
        }

    def seal(self) -> None:
        for log in (self.attempts, self.proposals):
            _seal(self._staging(log), log)


def _snapshot(state: State) -> Record:
    if len(state.initial_records) != INITIAL_PROPOSALS:
        raise _Uncertain("unexpected initialization count")
    for row in state.initial_records:
        _ops(row["candidate_after_repair"])
    return {
        "proposals": state.initial_records, "history": sorted(state.history),
        "archive": [asdict(state.archive[cell]) for cell in sorted(state.archive)],
        "rng": state.rng.bit_generator.state,
    }


def _inventory(path: Path) -> Record:
    result = {}
    for member in sorted(path.iterdir()):
        if member.name == _RECEIPT:
            continue
        if not member.is_file() or member.is_symlink() or member.name.endswith(".partial"):
            raise ValueError("unexpected evidence file")
        data = member.read_bytes()
        result[member.name] = {"sha256": _sha(data), "bytes": len(data)}
    return result


def _checksum(record: Record) -> Record:
    return {**record, "receipt_sha256": _sha(_json(record))}


def _run_block(
    task: Task, path: Path, entry: Record, proposal_for: ProposalFactory, steps: int
) -> Record:
    seed = entry["seed"]
    try:
        path.mkdir(mode=0o700)
        _sync_dir(path.parent)
    except OSError as exc:
        raise CollectionWriteError(f"Evidence directory creation failed ({type(exc).__name__})") from None
    files = {arm: _ArmFiles(path, task.name, seed, arm) for arm in ARMS}
    states: dict[Arm, State] = {}
    digests = {}
    outcomes = {_label(arm): {"status": "not_started"} for arm in ARMS}
    initial_status = "matched"
    reason = None
    for arm in ARMS:
        label = _label(arm)
        try:
            state = initialize(task, seed)
        except CollectionPause:
            initial_status, reason = "paused", "collection_pause"
            outcomes[label] = {"status": "paused", "phase": "initialization"}
            break
        except CollectionInfrastructureError:
            initial_status, reason = "technical_abort", "initialization_infrastructure_error"
            outcomes[label] = {"status": "technical_abort", "phase": "initialization"}
            break
        if any(state is prior or state.archive is prior.archive or state.rng is prior.rng
               or state.history is prior.history or state.initial_records is prior.initial_records
               for prior in states.values()):
            raise _Uncertain("initialization states must be independent")
        snapshot = _snapshot(state)
        digests[label] = _sha(_json(snapshot))
        for proposal in snapshot["proposals"]:
            files[arm].emit(proposal)
        states[arm] = state
    else:
        if len(set(digests.values())) != 1:
            initial_status, reason = "mismatch", "initialization_mismatch"
    initial = {"status": initial_status, "digests": digests,
               "reference_arm": next(iter(digests), None)}
    _atomic(path / _INITIAL, initial)

    submitted = []
    submissions = []
    if initial_status == "matched":
        stop, dispatch = Event(), Event()
        order = [ARMS[position ^ entry["offset"]] for position in range(len(ARMS))]

        def worker(arm: Arm) -> Record:
            log = files[arm]
            phase = "startup"

            def guarded_emit(row: Record) -> None:
                if row["event"] == "proposal_started" and stop.is_set():
                    raise _PeerStopped
                log.emit(row)

            def guarded_propose(name: str, parent: Genotype, prompt: str, emit: Emit) -> ProposalResult:
                if stop.is_set():
                    raise _PeerStopped
                result = propose(name, parent, prompt, emit)
                log.verify_result(result)
                return result

            dispatch.wait()
            try:
                if stop.is_set():
                    return {"status": "not_started"}
                propose = proposal_for(seed, arm)
                phase = "search"
                summary = run_trajectory(task, states[arm], arm, guarded_propose, guarded_emit, steps=steps)
                if log.finished != steps or log.flight is not None:
                    raise _Uncertain("trajectory is not fully logged")
                return {"status": "complete", "summary": summary}
            except CollectionPause:
                stop.set()
                if log.fault is not None:
                    raise log.fault
                return {"status": "paused", "step": log.flight}
            except TechnicalAbort as exc:
                if log.verified_no_response == exc.step:
                    return {"status": "technical_abort", "reason": exc.reason, "step": exc.step}
                stop.set()
                raise _Uncertain("unverified no-model-response abort") from None
            except CollectionInfrastructureError:
                # The factory is startup-only. During search an admitted
                # callback must have returned fully reconciled evidence first.
                if log.fault is not None:
                    stop.set()
                    raise log.fault
                if (log.finished < steps and (log.flight is None or (
                            log.request_result is not None and log.request_result["model_responses"] > 0
                        ))):
                    return {"status": "technical_abort", "reason": "infrastructure_error",
                            "phase": phase, "step": log.flight, "request_result": log.request_result}
                stop.set()
                raise
            except _PeerStopped:
                return {"status": "interrupted", "step": log.flight}
            except BaseException:
                stop.set()
                raise

        with ThreadPoolExecutor(max_workers=len(ARMS), thread_name_prefix="study3-nas") as pool:
            try:
                jobs = {}
                for arm in order:
                    launch_time = _now()
                    jobs[arm] = pool.submit(worker, arm)
                    submitted.append(_label(arm))
                    submissions.append({"arm": _label(arm), "submitted_at_utc": launch_time})
                _atomic(path / _DISPATCH, {"submitted_order": submitted, "submissions": submissions})
                dispatch.set()
                for arm in order:
                    outcomes[_label(arm)] = jobs[arm].result()
            except BaseException:
                stop.set()
                dispatch.set()
                raise

    statuses = {row["status"] for row in outcomes.values()}
    if initial_status == "paused" or "paused" in statuses:
        status, reason = "paused", "collection_pause"
    elif initial_status != "matched" or "technical_abort" in statuses:
        status = "technical_abort"
        if reason is None:
            reason = ("infrastructure_error" if any(
                row.get("reason") == "infrastructure_error" for row in outcomes.values()
            ) else "no_model_response")
    elif statuses == {"complete"}:
        status = "complete"
    else:
        raise _Uncertain("batch ended without a verified terminal outcome")

    for log in files.values():
        log.seal()
    receipt = _checksum({
        **entry, "status": status, "reason": reason, "initialization": initial,
        "submitted_order": submitted, "submissions": submissions,
        "arms": outcomes, "files": _inventory(path),
    })
    _atomic(path / _RECEIPT, receipt)
    return receipt


def _verify_block(path: Path, entry: Record) -> Record:
    receipt_path = path / _RECEIPT
    if not receipt_path.is_file() or receipt_path.is_symlink():
        raise ValueError("no committed block receipt")
    receipt = _object(receipt_path.read_bytes())
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if (_checksum(body) != receipt or _json({key: receipt[key] for key in entry}) != _json(entry)
            or receipt.get("status") not in _SEALED_STATUSES):
        raise ValueError("invalid block receipt")
    required = {_INITIAL, *(name for arm in ARMS for name in _log_names(_label(arm)))}
    if receipt["initialization"]["status"] == "matched":
        required.add(_DISPATCH)
    evidence = _inventory(path)
    if evidence.keys() != required or evidence != receipt.get("files"):
        raise ValueError("missing or changed block evidence")
    return receipt


def _read_claims(output: Path, seeds: set[int]) -> set[int]:
    """Detect missing claims or evidence directories, including at the tail."""
    witnessed = set()
    for member in output.iterdir():
        name = member.name
        if name in {_MANIFEST, _SUMMARY, _SUMMARY + ".partial"}:
            continue
        if name.startswith("seed-") and name.endswith(".json"):
            seed = int(name[5:-5])
            if name != f"seed-{seed}.json" or member.is_symlink() or not member.is_file():
                raise ValueError("invalid seed claim")
        elif name.isdecimal() and not member.is_symlink() and member.is_dir():
            seed = int(name)
            if name != str(seed):
                raise ValueError("invalid seed directory")
        else:
            raise ValueError("unexpected collection artifact")
        if seed not in seeds:
            raise ValueError("seed outside collection schedule")
        witnessed.add(seed)
    return witnessed


def _seeds(items: Iterable[int]) -> list[int]:
    result = list(items)
    if any(type(seed) is not int or seed < 0 for seed in result) or len(set(result)) != len(result):
        raise ValueError("expected distinct nonnegative integer seeds")
    return sorted(result)


def collect(
    task: Task, output: Path, proposal_for: ProposalFactory, *,
    planned: Iterable[int] = range(306001, 306021),
    reserves: Iterable[int] = range(306021, 306026),
    steps: int = 200, target: int = 20, resume: bool = False,
    manifest: Mapping[str, object] | None = None,
    reconciled_pause_receipt_sha256: str | None = None,
    earlier_reconciled_pause_receipt_sha256: str | None = None,
) -> Record:
    """Collect complete, matched eight-arm blocks into an exclusive directory.

    Run planned blocks before reserves. A reserve uses its own launch offset
    in reserve order, independent of the planned block it replaces.
    A sealed global pause remains paused on ordinary resume; unsealed work
    needs manual reconciliation. A separately audited staged copy must end at
    the named terminal paused receipt and contain no summary or partial summary.
    If the prefix contains an already reconciled pause, the caller must name
    that earlier receipt too. Both must be verified in schedule order before
    any new work starts. Named receipts stay unchanged and count as exclusions.
    The collector checks the journal boundary; the caller must audit the pauses.

    An adapter must emit one numbered V4 attempt receipt per attempt, with
    boolean ``model_response`` and ``schema_valid`` fields, before returning
    its result.
    """
    pending_pauses: deque[str] = deque()
    if reconciled_pause_receipt_sha256 is not None and (
        resume is not True
        or not isinstance(reconciled_pause_receipt_sha256, str)
        or re.fullmatch(r"[a-f0-9]{64}", reconciled_pause_receipt_sha256) is None
    ):
        raise ValueError("A reconciled pause requires resume=True and a receipt SHA-256 digest")
    if earlier_reconciled_pause_receipt_sha256 is not None:
        if (reconciled_pause_receipt_sha256 is None
                or not isinstance(earlier_reconciled_pause_receipt_sha256, str)
                or re.fullmatch(r"[a-f0-9]{64}", earlier_reconciled_pause_receipt_sha256) is None
                or earlier_reconciled_pause_receipt_sha256 == reconciled_pause_receipt_sha256):
            raise ValueError("An earlier reconciled pause requires a distinct receipt SHA-256 digest "
                             "and a terminal reconciled pause")
        pending_pauses.append(earlier_reconciled_pause_receipt_sha256)
    if reconciled_pause_receipt_sha256 is not None:
        pending_pauses.append(reconciled_pause_receipt_sha256)
    if task.name not in {"nas", "nas201"}:
        raise ValueError("Study 3 collection requires NAS")
    if type(steps) is not int or steps < 1 or type(target) is not int or not 1 <= target <= len(OFFSETS):
        raise ValueError("expected a positive horizon and a target in 1..20")
    planned_seeds, reserve_seeds = _seeds(planned), _seeds(reserves)
    if (len(planned_seeds) > len(OFFSETS) or len(reserve_seeds) > len(RESERVE_OFFSETS)
            or set(planned_seeds) & set(reserve_seeds)):
        raise ValueError("expected at most 20 planned seeds and five disjoint reserves")
    config = _object(_json({
        "schema": "nas-study3-collection-v1", "task": task.name, "resolution": task.resolution,
        "planned": planned_seeds, "reserves": reserve_seeds, "steps": steps, "target": target,
        "arms": ARMS, "offsets": OFFSETS, "reserve_offsets": RESERVE_OFFSETS,
        "manifest": None if manifest is None else dict(manifest),
    }))
    summary: Record = {
        "status": "incomplete", "complete_seeds": [], "used_reserves": [],
        "blocks": [], "reconciliation": None,
    }

    def manual(reason: str, seed: int | None = None, exception_type: str | None = None) -> Record:
        summary.update(status="manual_reconciliation", reconciliation={
            "reason": reason, "seed": seed, "exception_type": exception_type,
        })
        return summary

    with _claim(output, resume):
        stored_summary = None
        if resume:
            try:
                manifest_path = output / _MANIFEST
                if pending_pauses and (manifest_path.is_symlink() or not manifest_path.is_file()):
                    raise ValueError("expected a sealed manifest file")
                stored = _object(manifest_path.read_bytes())
            except (OSError, ValueError, RecursionError):
                return manual("missing_or_invalid_manifest")
            if _json(stored) != _json(config):
                raise ValueError("resume configuration differs from the collection manifest")
            try:
                witnessed = _read_claims(output, set(planned_seeds) | set(reserve_seeds))
            except (OSError, ValueError):
                return manual("invalid_collection_artifacts")
            summary_path = output / _SUMMARY
            if pending_pauses and any(
                path.exists() or path.is_symlink()
                for path in (summary_path, output / (_SUMMARY + ".partial"))
            ):
                return manual("reconciled_pause_requires_prefix_without_summary")
            if summary_path.exists() or summary_path.is_symlink():
                try:
                    if not summary_path.is_file() or summary_path.is_symlink():
                        raise ValueError("expected a sealed summary file")
                    stored_summary = _object(summary_path.read_bytes())
                except (OSError, ValueError, RecursionError):
                    return manual("invalid_collection_summary")
        else:
            _atomic(output / _MANIFEST, config)
            witnessed = set()
        previous = None
        manifest_sha = _sha(_json(config))
        planned_queue = deque(enumerate(planned_seeds))
        reserves_left = deque(enumerate(reserve_seeds))
        excluded: deque[tuple[int, int]] = deque()

        while len(summary["complete_seeds"]) < target and (planned_queue or (excluded and reserves_left)):
            if planned_queue:
                slot, seed = planned_queue.popleft()
                replaces = None
                offset = OFFSETS[slot]
            else:
                reserve_index, seed = reserves_left.popleft()
                slot, replaces = excluded.popleft()
                offset = RESERVE_OFFSETS[reserve_index]
            entry = {
                "seed": seed, "source": "planned" if replaces is None else "reserve",
                "replaces_seed": replaces, "planned_slot": slot, "offset": offset,
                "manifest_sha256": manifest_sha, "previous_receipt_sha256": previous,
            }
            path, claim = output / str(seed), output / f"seed-{seed}.json"
            if seed in witnessed:
                try:
                    if _json(_object(claim.read_bytes())) != _json(entry):
                        raise ValueError("seed claim does not match schedule")
                except (OSError, ValueError, RecursionError):
                    return manual("missing_or_invalid_seed_claim", seed)
                if replaces is not None:
                    summary["used_reserves"].append(seed)
                if not (path / _RECEIPT).exists():
                    try:
                        failure = _object((path / "fault.json").read_bytes()).get("exception_type")
                    except (OSError, ValueError, RecursionError):
                        failure = None
                    return manual("uncommitted_block", seed, failure)
                try:
                    receipt = _verify_block(path, entry)
                except (OSError, ValueError, KeyError, TypeError, RecursionError):
                    return manual("corrupt_block", seed)
                witnessed.remove(seed)
            elif witnessed:
                return manual("gap_before_existing_blocks", seed)
            elif pending_pauses:
                # This traversal is evidence-only until all named pauses are
                # verified and the staged inventory ends at the terminal one.
                return manual("missing_reconciled_pause", seed)
            elif stored_summary is not None:
                # The summary is only a witness. Never use it to adopt missing
                # receipts, or write new claims beyond a witnessed terminal run.
                return manual("summary_without_expected_block", seed)
            else:
                _atomic(claim, entry)
                if replaces is not None:
                    summary["used_reserves"].append(seed)
                try:
                    receipt = _run_block(task, path, entry, proposal_for, steps)
                except CollectionWriteError:
                    raise
                except BaseException as exc:
                    # Preserve the claim/partials and only record the exception class.
                    _atomic(path / "fault.json", {"exception_type": type(exc).__name__})
                    if not isinstance(exc, Exception):
                        raise
                    return manual("block_interrupted", seed, type(exc).__name__)

            previous = receipt["receipt_sha256"]
            summary["blocks"].append(receipt)
            if receipt["status"] == "paused":
                if not pending_pauses:
                    summary["status"] = "paused"
                    break
                if previous != pending_pauses[0]:
                    return manual("reconciled_pause_receipt_mismatch", seed)
                if len(pending_pauses) == 1 and witnessed:
                    return manual("blocks_after_reconciled_pause", min(witnessed))
                pending_pauses.popleft()
            if receipt["status"] == "complete":
                summary["complete_seeds"].append(seed)
            else:
                excluded.append((slot, seed))

        if witnessed:
            return manual("blocks_after_terminal_schedule", min(witnessed))
        if pending_pauses:
            return manual("missing_reconciled_pause")
        if len(summary["complete_seeds"]) == target:
            summary["status"] = "complete"
        if stored_summary is not None:
            if _json(stored_summary) != _json(summary):
                return manual("summary_disagrees_with_receipts")
        else:
            _atomic(output / _SUMMARY, summary, derived=True)
        return summary
