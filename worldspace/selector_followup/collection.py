"""V4 matched-set scheduling, independent of the proposal transport.

The output directory is an exclusive, one-run claim. Keep it on pause, crash,
or write failure. No in-place resume or automatic retry is supported: reconcile
the durable journal and arm files before deciding how to continue manually.
Only a terminal journal record and its matching summary seal the run; an
unfinished set cannot be counted or automatically replaced during recovery.
"""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock

from scripts.deepseek_selector_api import CollectionPause
from worldspace.selector_followup.search import (
    Emit,
    Genotype,
    ProposalResult,
    Record,
    State,
    Task,
    TechnicalAbort,
    initial_digest,
    initialize,
    run_stubbed_arm,
)

SEARCH_STEPS = 200
_TASK_ARMS = {
    "nas": ("D-U", "D-M", "G-U", "G-M", "R-U"),
    "nas201": ("D-U", "D-M", "G-U", "G-M", "R-U"),
    "binary": ("D-U", "D-M", "G-U", "G-M"),
}
_DEEPSEEK_ARMS = ("D-U", "D-M")
ProposalCallback = Callable[[str, Genotype, Emit], ProposalResult]
ProposalFactory = Callable[[str, int, str], ProposalCallback]
SeedStream = Iterable[int] | Mapping[str, Iterable[int]]


class CollectionInfrastructureError(RuntimeError):
    """An adapter can explicitly flag an independent process/evaluator failure."""


class CollectionWriteError(RuntimeError):
    """The evidence could not be committed; stop without spending a reserve."""


class _PeerStopped(Exception):
    """This arm must not make further requests after an independent hard stop."""


_INFRASTRUCTURE_ERRORS = (OSError, EOFError, CollectionInfrastructureError)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _make_directory(path: Path, *, claim: bool = False) -> None:
    try:
        path.mkdir()
        _sync_directory(path.parent)
    except FileExistsError:
        if claim:
            raise FileExistsError("Collection output must be a fresh directory") from None
        raise CollectionWriteError("Collection evidence directory already exists") from None
    except OSError as exc:
        raise CollectionWriteError(f"Cannot create collection directory ({type(exc).__name__})") from None


def _write(path: Path, mode: str, data: bytes = b"") -> None:
    try:
        with path.open(mode) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode == "xb":
            _sync_directory(path.parent)
    except OSError as exc:
        raise CollectionWriteError(f"Cannot persist collection evidence ({type(exc).__name__})") from None


def _json_line(record: Record) -> bytes:
    return (json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


class _Log:
    def __init__(self, path: Path):
        self.path = path
        _write(path, "xb")

    def append(self, record: Record) -> None:
        _write(self.path, "ab", _json_line(record))


def _ordered_streams(value: SeedStream, tasks: Mapping[str, Task]) -> dict[str, list[int]]:
    if isinstance(value, Mapping):
        if value.keys() != tasks.keys():
            raise ValueError("Seed streams must be supplied for each task")
        raw = {name: list(value[name]) for name in tasks}
    else:
        seeds = list(value)
        raw = {name: seeds for name in tasks}
    for seeds in raw.values():
        if any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError("Seeds must be nonnegative integers")
        if len(set(seeds)) != len(seeds):
            raise ValueError("A task's seed stream cannot contain duplicates")
    return {name: sorted(seeds) for name, seeds in raw.items()}


class _SeedSet:
    def __init__(
        self,
        task: Task,
        seed: int,
        source: str,
        replaces_seed: int | None,
        output: Path,
        journal: _Log,
        proposal_for: ProposalFactory,
    ):
        self.task = task
        self.proposal_for = proposal_for
        self.seed = seed
        relative = Path(task.name) / str(seed)
        _make_directory(output / relative)
        self.journal = journal
        self._lock = Lock()
        self._first_entered = Event()
        self._stop = Event()
        self._starts: list[Record] = []
        self._order = _DEEPSEEK_ARMS if seed % 2 else _DEEPSEEK_ARMS[::-1]
        self.logs = {
            arm: _Log(output / relative / f"{arm}.jsonl") for arm in _TASK_ARMS[task.name]
        }
        self.arms = {
            arm: {
                "status": "not_started",
                "log": (relative / f"{arm}.jsonl").as_posix(),
                "started_at_utc": None,
                "http_attempts_logged": 0,
                "search_records_logged": 0,
            }
            for arm in self.logs
        }
        self.initial_check: Record = {"status": "not_checked", "digests": {}}
        self._event("set_started", source=source, replaces_seed=replaces_seed,
                    arms={arm: info["log"] for arm, info in self.arms.items()})

    def _event(self, event: str, **fields: object) -> None:
        self.journal.append({
            "event": event, "task": self.task.name, "seed": self.seed,
            "at_utc": _now(), **fields,
        })

    def _emit(self, arm: str, record: Record) -> None:
        self.logs[arm].append({**record, "task": self.task.name, "seed": self.seed, "arm": arm})
        if record["event"] == "attempt":
            self.arms[arm]["http_attempts_logged"] += 1
        elif record["event"] == "proposal" and record["phase"] == "search":
            self.arms[arm]["search_records_logged"] += 1

    def _start(self, arm: str) -> None:
        started = _now()
        self._event("arm_started", arm=arm, started_at_utc=started)
        self.arms[arm]["started_at_utc"] = started
        if arm in self._order:
            self._starts.append({"arm": arm, "started_at_utc": started})

    def _record_exit(self, arm: str) -> None:
        info = self.arms[arm]
        info["ended_at_utc"] = _now()
        self._emit(arm, {"event": "arm_execution_finished", **info})

    def _preflight(self) -> dict[str, State]:
        states = {}
        digests = self.initial_check["digests"]
        for arm in self.arms:
            try:
                state = initialize(self.task, self.seed)
            except CollectionPause as exc:
                self.arms[arm].update(status="paused", reason="collection_pause",
                                      exception_type=type(exc).__name__, phase="initialization")
                self.initial_check.update(status="paused", triggering_arm=arm)
                break
            except _INFRASTRUCTURE_ERRORS as exc:
                self.arms[arm].update(status="technical_abort", reason="infrastructure_error",
                                      exception_type=type(exc).__name__, phase="initialization")
                self.initial_check.update(status="technical_abort", triggering_arm=arm)
                break
            digest = initial_digest(state.archive)
            for record in state.initial_records:
                self._emit(arm, record)
            self._emit(arm, {
                "event": "initial_archive", "digest": digest,
                "elites": [asdict(state.archive[cell]) for cell in sorted(state.archive)],
            })
            states[arm] = state
            digests[arm] = digest
        else:
            reference = next(iter(digests))
            differing = [arm for arm, digest in digests.items() if digest != digests[reference]]
            self.initial_check.update(
                status="mismatch" if differing else "matched",
                reference_arm=reference, differing_arms=differing,
            )
        self._event("initial_check", **self.initial_check)
        return states

    def _run_arm(self, arm: str, state: State) -> None:
        info = self.arms[arm]
        propose = None
        phase = "search"

        def guarded_propose(task: str, parent: Genotype, log: Emit) -> ProposalResult:
            nonlocal propose, phase
            phase = "proposal"
            if self._stop.is_set():
                raise _PeerStopped
            if propose is None:
                with self._lock:
                    if self._stop.is_set():
                        raise _PeerStopped
                    self._start(arm)
                propose = self.proposal_for(task, self.seed, arm)
                # This orders arm launches, not HTTP completion or arrival at
                # the provider. The transport logs its own attempt timestamps.
                if arm == self._order[0]:
                    self._first_entered.set()
                if self._stop.is_set():
                    raise _PeerStopped
            result = propose(task, parent, log)
            phase = "search"
            return result

        try:
            if arm not in self._order:
                self._start(arm)
            summary = run_stubbed_arm(
                self.task, state, arm, guarded_propose if arm in self._order else None,
                lambda record: self._emit(arm, record), steps=SEARCH_STEPS,
            )
            self._emit(arm, {"event": "arm_summary", **summary})
            info["status"] = "complete"
        except TechnicalAbort as exc:
            info.update(status="technical_abort", reason="no_model_response", step=exc.step,
                        exception_type=type(exc).__name__, phase=phase)
        except CollectionPause as exc:
            self._stop.set()
            info.update(status="paused", reason="collection_pause",
                        exception_type=type(exc).__name__, phase=phase)
        except _INFRASTRUCTURE_ERRORS as exc:
            info.update(status="technical_abort", reason="infrastructure_error",
                        exception_type=type(exc).__name__, phase=phase)
        except _PeerStopped:
            info.update(status="interrupted" if info["started_at_utc"] else "not_started",
                        reason="peer_stopped")
        if info["status"] != "not_started":
            self._record_exit(arm)

    def _run_pair(self, states: Mapping[str, State]) -> None:
        dispatched = Event()

        def worker(arm: str, first: bool) -> None:
            try:
                dispatched.wait()
                if not first:
                    self._first_entered.wait()
                    if self.arms[self._order[0]]["started_at_utc"] is None:
                        self.arms[arm]["reason"] = "first_arm_not_started"
                        return
                if self._stop.is_set():
                    self.arms[arm]["reason"] = "peer_stopped"
                    return
                self._run_arm(arm, states[arm])
            except BaseException:
                self._stop.set()
                raise
            finally:
                if first:
                    self._first_entered.set()

        self._event("pair_dispatched", expected_order=list(self._order), workers=2)
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="selector-followup") as executor:
            try:
                first = executor.submit(worker, self._order[0], True)
                second = executor.submit(worker, self._order[1], False)
                dispatched.set()
                # Resolve both receipts before deciding whether any failure is replaceable.
                first.result()
                second.result()
            except BaseException:
                self._stop.set()
                self._first_entered.set()
                dispatched.set()
                raise

    def run(self, source: str, replaces_seed: int | None) -> Record:
        states = self._preflight()
        matched = self.initial_check["status"] == "matched"
        if matched:
            self._run_pair(states)
            if all(self.arms[arm]["status"] == "complete" for arm in self._order):
                for arm in self.logs:
                    if arm not in self._order:
                        self._run_arm(arm, states[arm])
                        if self.arms[arm]["status"] != "complete":
                            break
        paused = [arm for arm, info in self.arms.items() if info["status"] == "paused"]
        triggers = [arm for arm, info in self.arms.items() if info["status"] == "technical_abort"]
        status = "paused" if paused else (
            "technical_abort" if triggers or not matched else "complete"
        )
        actual_order = [start["arm"] for start in self._starts]
        dispatch = {
            "expected_order": list(self._order), "actual_order": actual_order,
            "starts": self._starts, "dispatched": matched,
            "departure": None if actual_order == list(self._order) else (
                "initial_check_failed" if not matched else "incomplete_pair_launch"
            ),
        }
        for arm, info in self.arms.items():
            if status == "complete":
                info["pairing"] = "retained"
            elif info["status"] in {"technical_abort", "paused", "not_started"}:
                info["pairing"] = info["status"]
                if info["status"] == "not_started":
                    info.setdefault("reason", "initial_check_failed" if not matched else "peer_failed")
            else:
                info["pairing"] = "discarded_for_pairing"
            info.setdefault("ended_at_utc", _now())
            self._emit(arm, {"event": "arm_finished", **info})
        outcome = {
            "seed": self.seed, "source": source, "replaces_seed": replaces_seed,
            "status": status, "initial_check": self.initial_check, "dispatch": dispatch,
            "reason": (
                "collection_pause" if paused else
                "initial_archive_mismatch" if self.initial_check["status"] == "mismatch" else
                "arm_technical_abort" if triggers else None
            ),
            "triggering_arms": triggers, "paused_arms": paused, "arms": self.arms,
        }
        self._event("set_finished", **{key: val for key, val in outcome.items() if key != "seed"})
        return outcome


def run_collection(
    tasks: Mapping[str, Task],
    output: Path,
    proposal_for: ProposalFactory,
    *,
    planned: SeedStream,
    reserves: SeedStream,
    target: int = 20,
) -> Record:
    """Collect a paired schedule into a new directory under an existing parent.

    Shared streams are copied per task, not consumed globally. Planned seeds
    precede reserves, each in ascending order. Only an independent technical
    abort earns a replacement. A collection pause never earns one and takes
    precedence over an abort in the same pair.
    """
    if type(target) is not int or target < 1:
        raise ValueError("Target must be a positive integer")
    if not tasks or any(name not in _TASK_ARMS or task.name != name for name, task in tasks.items()):
        raise ValueError("Tasks must be keyed by their registered task names")
    planned_seeds = _ordered_streams(planned, tasks)
    reserve_seeds = _ordered_streams(reserves, tasks)
    for name in tasks:
        if planned_seeds[name] and reserve_seeds[name] and planned_seeds[name][-1] >= reserve_seeds[name][0]:
            raise ValueError("Reserve seeds must be distinct and after all planned seeds")
    _make_directory(output, claim=True)
    journal = _Log(output / "collection.jsonl")
    journal.append({
        "event": "collection_started", "protocol": "qd-deepseek-selector-v4", "at_utc": _now(),
        "planned": planned_seeds, "reserves": reserve_seeds, "target": target,
        "search_steps": SEARCH_STEPS,
    })
    result: Record = {
        "status": "incomplete",
        "tasks": {
            name: {"status": "pending", "complete_seeds": [], "consumed_reserves": [], "sets": []}
            for name in tasks
        },
    }

    try:
        for name, task in tasks.items():
            _make_directory(output / name)
            entry = result["tasks"][name]
            queue = deque(planned_seeds[name])
            reserves_left = deque(reserve_seeds[name])
            excluded = deque()
            while len(entry["complete_seeds"]) < target and (queue or (excluded and reserves_left)):
                if queue:
                    seed, source, replaces_seed = queue.popleft(), "planned", None
                else:
                    seed, source, replaces_seed = reserves_left.popleft(), "reserve", excluded.popleft()
                    entry["consumed_reserves"].append(seed)
                seed_set = _SeedSet(task, seed, source, replaces_seed, output, journal, proposal_for)
                outcome = seed_set.run(source, replaces_seed)
                entry["sets"].append(outcome)
                if outcome["status"] == "paused":
                    entry["status"] = result["status"] = "paused"
                    break
                if outcome["status"] == "complete":
                    entry["complete_seeds"].append(seed)
                else:
                    excluded.append(seed)
            if result["status"] == "paused":
                break
            entry["status"] = "complete" if len(entry["complete_seeds"]) == target else "incomplete"
        for entry in result["tasks"].values():
            if entry["status"] == "pending":
                entry["status"] = "paused"
            entry["descriptive_only"] = {"complete": False, "incomplete": True}.get(entry["status"])
        if all(entry["status"] == "complete" for entry in result["tasks"].values()):
            result["status"] = "complete"
        _write(output / "collection_summary.json", "xb", _json_line(result))
        journal.append({
            "event": "collection_finished", "at_utc": _now(), "status": result["status"],
            "summary": "collection_summary.json",
        })
    except CollectionWriteError:
        # A journal write may be the very operation that failed.
        raise
    except Exception as exc:
        journal.append({
            "event": "collection_interrupted", "at_utc": _now(),
            "exception_type": type(exc).__name__,
        })
        raise
    return result
