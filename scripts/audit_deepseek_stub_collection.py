#!/usr/bin/env python3
"""Audit a saved DeepSeek selector stub collection without running search or transport."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


ARMS = {
    "nas": ("D-U", "D-M", "G-U", "G-M", "R-U"),
    "binary": ("D-U", "D-M", "G-U", "G-M"),
}
PROTOCOL = "qd-deepseek-selector-v4"
SCENARIOS = ("baseline", "recovery", "pause")
CELLS = {"nas": 400, "binary": 100}
DEEPSEEK_ARMS = {"D-U", "D-M"}
INITIAL_STEPS = 20
SEARCH_STEPS = 200
BASE_SEEDS = tuple(range(305951, 305971))
RESERVE_SEEDS = tuple(range(305971, 305976))


class AuditError(ValueError):
    """A missing or inconsistent piece of audit evidence."""


def require(condition, reason):
    if not condition:
        raise AuditError(reason)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(_):
    raise AuditError("nonfinite JSON value")


def _read_record(text):
    result = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    require(isinstance(result, dict), "expected a JSON object")
    return result


def read_record(path):
    try:
        return _read_record(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise AuditError(f"{path.name}: missing, unreadable, or invalid JSON object") from exc


def read_ledger(path):
    try:
        with path.open(encoding="utf-8") as file:
            for line, text in enumerate(file, 1):
                try:
                    yield _read_record(text)
                except ValueError as exc:
                    raise AuditError(f"{path.name}:{line}: invalid JSON record") from exc
    except (OSError, UnicodeError) as exc:
        raise AuditError(f"{path.name}: missing or unreadable ledger") from exc


def _number(value):
    require(type(value) in (float, int) and math.isfinite(value), "expected a finite number")
    return value


def _close(observed, expected, reason):
    require(math.isclose(_number(observed), expected, rel_tol=0, abs_tol=1e-9), reason)


def _digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _replay_evaluation(archive, task, row):
    """Replay insertion from raw candidate/cell/fitness, not the claimed cumulative score."""
    cell = row.get("destination_cell")
    require(type(cell) is int and 0 <= cell < CELLS[task], "invalid destination cell")
    genotype = row.get("candidate_after_repair")
    require(isinstance(genotype, dict), "missing candidate genotype")
    fitness = _number(row.get("fitness"))
    old = archive.get(cell)
    incumbent = None if old is None else old["fitness"]
    require(row.get("destination_prior_occupied") is (old is not None),
            "destination occupancy does not match replayed archive")
    if incumbent is None:
        require("incumbent_fitness" in row and row["incumbent_fitness"] is None,
                "claimed incumbent in an empty cell")
        insertion, gain_new, gain_replacement = "new_cell", fitness, 0.0
    else:
        _close(row.get("incumbent_fitness"), incumbent, "wrong incumbent fitness")
        if fitness > incumbent:
            insertion, gain_new, gain_replacement = "replacement", 0.0, fitness - incumbent
        else:
            insertion, gain_new, gain_replacement = "rejected", 0.0, 0.0
    require(row.get("insertion") == insertion, "wrong insertion classification")
    if insertion != "rejected":
        archive[cell] = {"cell": cell, "genotype": genotype, "fitness": fitness}
    _close(row.get("gain_new"), gain_new, "new-cell gain does not match replay")
    _close(row.get("gain_replacement"), gain_replacement, "replacement gain does not match replay")
    _close(row.get("qd_score"), math.fsum(elite["fitness"] for elite in archive.values()),
           "QD score does not match replayed archive")
    require(type(row.get("coverage")) is int and row["coverage"] == len(archive),
            "coverage does not match replayed archive")


def _initial_archive(rows, task):
    require(isinstance(rows, list) and len(rows) == INITIAL_STEPS,
            "expected 20 initialization proposals")
    archive = {}
    for step, row in enumerate(rows, 1):
        require(isinstance(row, dict) and row.get("event") == "proposal"
                and row.get("task") == task and row.get("phase") == "initialization"
                and row.get("arm") is None and type(row.get("step")) is int and row["step"] == step
                and row.get("status") == "evaluated" and row.get("generator_used") == "random"
                and row.get("attempts") == 0 and row.get("model_responses") == 0,
                f"invalid initialization proposal at step {step}")
        _replay_evaluation(archive, task, row)
    return archive


def _check_auc(initial_qd, rows):
    """Check normalized 1..200 trapezoid and the weighted areas of the two gain series."""
    require(len(rows) == SEARCH_STEPS, "AUC requires 200 evaluated search steps")
    scores = []
    gained = []
    new_areas = []
    replacement_areas = []
    for step, row in enumerate(rows, 1):
        require(row.get("step") == step, "AUC requires ordered search steps")
        weight = 1 if step == 1 else (SEARCH_STEPS + 0.5 - step) / (SEARCH_STEPS - 1)
        new, replace = _number(row["gain_new"]), _number(row["gain_replacement"])
        gained.extend((new, replace))
        new_areas.append(weight * new)
        replacement_areas.append(weight * replace)
        _close(row["qd_score"], math.fsum((initial_qd, *gained)), "QD trace does not match gains")
        scores.append(row["qd_score"])
    auc = math.fsum((scores[0] / 2, *scores[1:-1], scores[-1] / 2)) / (SEARCH_STEPS - 1)
    new_auc, replacement_auc = math.fsum(new_areas), math.fsum(replacement_areas)
    _close(auc, math.fsum((initial_qd, new_auc, replacement_auc)),
           "normalized AUC does not match its gain decomposition")
    return auc, new_auc, replacement_auc


def _instant(value):
    require(isinstance(value, str), "missing UTC timestamp")
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise AuditError("invalid UTC timestamp") from exc
    require(stamp.tzinfo is not None and stamp.utcoffset().total_seconds() == 0,
            "expected UTC timestamp")
    return stamp


def _pair_order(seed):
    return ("D-U", "D-M") if seed % 2 else ("D-M", "D-U")


def _expected_slot(scenario, task, seed, arm, step):
    key = task, seed, arm, step
    if scenario == "recovery":
        if key == ("nas", BASE_SEEDS[0], "D-U", 3) or (
            task == "binary" and seed in BASE_SEEDS[:6] and arm == "D-M" and step == 2
        ):
            return "stub_no_model_response", 3
        if key == ("nas", BASE_SEEDS[1], "D-M", 2):
            return "stub_invalid_genotype", 3
    if scenario == "pause" and key == ("nas", BASE_SEEDS[0], "D-U", 2):
        return "stub_collection_pause", 1
    return "stub_valid", 1


def _check_attempt(row, slot, attempt, earliest):
    require(type(row.get("attempt")) is int and row["attempt"] == attempt,
            "attempt ordinal does not match the proposal slot")
    require(row.get("transport") == "stub" and "http_status" in row
            and row["http_status"] is None and row.get("usage_available") is False,
            "attempt is not unambiguously transport-free")
    require(set(row) == {
        "event", "task", "arm", "seed", "step", "attempt", "transport", "schema_status",
        "model_response", "schema_valid", "started_at_utc", "ended_at_utc", "http_status",
        "usage_available", "pause_reason",
    }, "attempt contains unexpected or missing stub-only fields")
    require(row.get("schema_status") == slot
            and row.get("model_response") is (slot != "stub_no_model_response")
            and row.get("schema_valid") is (slot == "stub_valid"),
            "attempt differs from the fixed stub scenario")
    reason = "stub release discrepancy" if slot == "stub_collection_pause" else None
    require("pause_reason" in row and row["pause_reason"] == reason,
            "attempt pause reason differs from the fixed stub scenario")
    started = _instant(row.get("started_at_utc"))
    ended = _instant(row.get("ended_at_utc"))
    require(earliest <= started <= ended,
            "stub attempt predates verified initialization, arm start, or prior attempt")
    return ended


def _check_search(rows, task, seed, arm, scenario, initial_archive, earliest, allow_interruption=False):
    """Audit the ordered proposal/attempt stream, allowing only known fault terminals."""
    archive = initial_archive.copy()
    initial_qd = math.fsum(elite["fitness"] for elite in archive.values())
    proposals = []
    step = 1
    n_attempts = n_fallbacks = slot_attempts = 0
    state = None
    for row in rows:
        require(state is None and step <= SEARCH_STEPS, "extra events after arm termination")
        require(row.get("task") == task and row.get("arm") == arm
                and type(row.get("step")) is int and row["step"] == step
                and type(row.get("seed")) is int and row["seed"] == seed,
                "mismatched or out-of-order task/seed/arm/step in arm ledger")
        slot, expected_attempts = (
            _expected_slot(scenario, task, seed, arm, step) if arm in DEEPSEEK_ARMS else (None, 0)
        )
        if row.get("event") == "attempt":
            slot_attempts += 1
            n_attempts += 1
            require(slot_attempts <= expected_attempts, "unexpected or extra attempt")
            earliest = _check_attempt(row, slot, slot_attempts, earliest)
            if slot == "stub_collection_pause":
                state = "paused"
            continue
        require(row.get("event") == "proposal" and row.get("phase") == "search",
                "unexpected event or phase in arm ledger")
        require(slot_attempts == expected_attempts and type(row.get("attempts")) is int
                and row["attempts"] == slot_attempts and type(row.get("model_responses")) is int
                and row["model_responses"] == (0 if slot == "stub_no_model_response" else slot_attempts),
                "proposal is missing matching retained attempts or response counts")
        if slot == "stub_no_model_response":
            require(row.get("status") == "technical_abort"
                    and row.get("abort_reason") == "no_model_response"
                    and row.get("fallback") is False and row.get("qd_score") is None
                    and row.get("generator_used") is None,
                    "response-free slot must retain a technical abort without evaluation")
            state = "technical_abort"
            continue
        fallback = slot == "stub_invalid_genotype"
        n_fallbacks += int(fallback)
        generator = ("deepseek" if slot == "stub_valid" else
                     "random" if arm == "R-U" else "mutation")
        require(row.get("status") == "evaluated" and row.get("fallback") is fallback
                and row.get("generator_used") == generator,
                "wrong proposal outcome or fallback for the fixed stub scenario")
        if slot == "stub_valid":
            require(row.get("candidate_after_repair") == row.get("parent_genotype"),
                    "valid stub should return the logged parent")
        _replay_evaluation(archive, task, row)
        proposals.append(row)
        step += 1
        slot_attempts = 0
    if len(proposals) == SEARCH_STEPS:
        state = "complete"
    if state is None and allow_interruption and slot_attempts == 0:
        state = "interrupted"
    require(state is not None, "arm log is truncated or missing its terminal fault")
    auc = _check_auc(initial_qd, proposals) if state == "complete" else None
    return state, len(proposals), n_attempts, n_fallbacks, auc


def _inventory(path, expected):
    try:
        files = list(path.iterdir())
    except OSError as exc:
        raise AuditError("missing or unreadable evidence directory") from exc
    require({file.name for file in files} == set(expected), "missing or unexpected evidence files")
    require(not any(file.is_symlink() for file in files), "symlink in evidence files")


def _tagged(row, task, seed, arm=None):
    return (row.get("task") == task and type(row.get("seed")) is int and row["seed"] == seed
            and (arm is None or row.get("arm") == arm))


def _audit_arm(path, task, seed, arm, scenario, initial_at, started, expected_status,
               expected_footer):
    rows = list(read_ledger(path))
    require(len(rows) >= INITIAL_STEPS + 2, "missing initialization or terminal arm records")
    require(all(_tagged(row, task, seed, arm) for row in rows), "arm log contains foreign data")
    initial_rows = rows[:INITIAL_STEPS]
    archive = _initial_archive([dict(row, arm=None) for row in initial_rows], task)
    cells = [archive[cell] for cell in sorted(archive)]
    snapshot = rows[INITIAL_STEPS]
    require(snapshot.get("event") == "initial_archive" and isinstance(snapshot.get("elites"), list),
            "expected persisted initial archive before search or attempts")
    recorded_elites = snapshot["elites"]
    require(all(isinstance(elite, dict) and {"cell", "genotype", "fitness"} <= elite.keys()
                for elite in recorded_elites), "malformed initial archive")
    reduced = [{key: elite[key] for key in ("cell", "genotype", "fitness")}
               for elite in recorded_elites]
    digest = _digest(cells)
    require(_digest(reduced) == digest and snapshot.get("digest") == digest,
            "recorded initial archive or digest disagrees with initialization replay")

    footer = rows[-1]
    require(footer == {**expected_footer, "event": "arm_finished",
                       "task": task, "seed": seed, "arm": arm},
            "arm disposition does not match journal")
    require(footer.get("log") == f"{task}/{seed}/{arm}.jsonl", "incorrect arm log path")
    search = rows[INITIAL_STEPS + 1:-1]
    execution = (search.pop() if search and search[-1].get("event") == "arm_execution_finished"
                 else None)
    if execution is None:
        require(started is None, "started arm is missing its execution end record")
    else:
        require(execution == {**{key: value for key, value in footer.items() if key != "pairing"},
                               "event": "arm_execution_finished"},
                "execution end disagrees with final arm disposition")
    summary = search.pop() if search and search[-1].get("event") == "arm_summary" else None
    expected_statuses = (expected_status,) if isinstance(expected_status, str) else expected_status
    if started is None:
        require(not search and summary is None and "not_started" in expected_statuses,
                "unstarted arm contains search evidence")
        status, steps, attempts, fallbacks, auc = "not_started", 0, 0, 0, None
        earliest = initial_at
    else:
        earliest = _instant(started)
        require(initial_at <= earliest and footer.get("started_at_utc") == started,
                "arm start does not follow verified initialization")
        status, steps, attempts, fallbacks, auc = _check_search(
            search, task, seed, arm, scenario, archive, earliest,
            allow_interruption="interrupted" in expected_statuses,
        )
    require(status in expected_statuses and footer.get("status") == status,
            "arm did not reach its expected stub scenario disposition")
    if status == "technical_abort":
        require(footer.get("reason") == "no_model_response" and footer.get("step") == steps + 1,
                "technical-abort receipt does not identify the retained failure")
    elif status == "paused":
        require(footer.get("reason") == "collection_pause", "incorrect pause receipt")
    elif status == "interrupted":
        require(footer.get("reason") == "peer_stopped", "incorrect interrupted peer receipt")
    require(footer.get("started_at_utc") == started
            and footer.get("http_attempts_logged") == attempts
            and footer.get("search_records_logged") == steps + int(status == "technical_abort"),
            "arm footer counts or start do not match ledgers")
    ended = _instant(footer.get("ended_at_utc"))
    require(ended >= earliest
            and all(_instant(row.get("ended_at_utc")) <= ended for row in search
                    if row.get("event") == "attempt"), "arm finished before its recorded work")
    if summary is None:
        require(status != "complete", "completed arm has no retained summary")
    else:
        require(status == "complete" and summary.get("completed") is True
                and summary.get("steps") == SEARCH_STEPS and summary.get("attempts") == attempts
                and summary.get("fallbacks") == fallbacks and summary.get("model_responses") == attempts
                and summary.get("model_accepts") == (steps - fallbacks if arm in DEEPSEEK_ARMS else 0),
                "arm summary contradicts the retained steps or attempts")
        require(summary.get("qd_scores") == [row["qd_score"] for row in search
                                            if row["event"] == "proposal"]
                and summary.get("coverages") == [row["coverage"] for row in search
                                                 if row["event"] == "proposal"],
                "arm summary curves contradict proposal records")
        _close(summary.get("initial_qd_score"),
               math.fsum(elite["fitness"] for elite in archive.values()),
               "arm summary contradicts the replayed initial archive")
        require(summary.get("initial_coverage") == len(archive),
                "arm summary contradicts replayed initial coverage")
    return digest, status, steps, attempts, fallbacks, auc


def _schedule(scenario):
    """Fixed, independent expectation: (seed, replaced seed, receipt status, fault arm)."""
    if scenario == "pause":
        return {"nas": [(BASE_SEEDS[0], None, "paused", "D-U")], "binary": []}
    schedule = {}
    for task in ARMS:
        failures = BASE_SEEDS[:1 if task == "nas" else 6] if scenario == "recovery" else ()
        abort_arm = "D-U" if task == "nas" else "D-M"
        schedule[task] = [
            (seed, None, "technical_abort", abort_arm) if seed in failures else
            (seed, None, "complete", None)
            for seed in BASE_SEEDS
        ] + [(reserve, failed, "complete", None)
             for reserve, failed in zip(RESERVE_SEEDS, failures)]
    return schedule


def _take(journal, event):
    require(bool(journal) and journal[0].get("event") == event,
            f"missing or out-of-order {event} journal record")
    return journal.popleft()


def _check_set(root, journal, scenario, task, seed, replaced, set_status, fault_arm):
    arms = ARMS[task]
    source = "planned" if replaced is None else "reserve"
    expected_order = list(_pair_order(seed))
    directory = root / task / str(seed)
    _inventory(directory, (f"{arm}.jsonl" for arm in arms))
    started_set = _take(journal, "set_started")
    require(_tagged(started_set, task, seed) and started_set.get("source") == source
            and "replaces_seed" in started_set and started_set["replaces_seed"] == replaced
            and started_set.get("arms") == {arm: f"{task}/{seed}/{arm}.jsonl" for arm in arms},
            "set start disagrees with fixed task/seed schedule, FIFO replacements, or arms")

    initial = _take(journal, "initial_check")
    require(_tagged(initial, task, seed) and initial.get("status") == "matched"
            and initial.get("reference_arm") == arms[0] and initial.get("differing_arms") == []
            and isinstance(initial.get("digests"), dict) and set(initial["digests"]) == set(arms),
            "full matched initial archives must be verified before dispatch")
    initial_at = _instant(initial["at_utc"])
    dispatched = _take(journal, "pair_dispatched")
    require(_tagged(dispatched, task, seed) and dispatched.get("expected_order") == expected_order
            and dispatched.get("workers") == 2, "wrong parity order or paired worker count")
    starts = {}
    while journal and journal[0].get("event") == "arm_started":
        record = _take(journal, "arm_started")
        arm = record.get("arm")
        moment = record.get("started_at_utc")
        require(_tagged(record, task, seed) and arm in arms and arm not in starts,
                "foreign, unexpected, or duplicate arm start")
        require(_instant(dispatched["at_utc"]) <= _instant(moment) <= _instant(record["at_utc"]),
                "arm start does not follow paired dispatch")
        starts[arm] = moment
    order = list(starts)
    if set_status == "paused":
        require(order in (expected_order[:1], expected_order), "bad pause pair launch order")
    else:
        target_order = expected_order + (list(arms[2:]) if set_status == "complete" else [])
        require(order == target_order, "observed arm starts differ from required full parity order")
    pair_started = [arm for arm in order if arm in DEEPSEEK_ARMS]

    finished = _take(journal, "set_finished")
    expected_reason = {"complete": None, "technical_abort": "arm_technical_abort",
                       "paused": "collection_pause"}[set_status]
    require(_tagged(finished, task, seed) and finished.get("status") == set_status
            and "reason" in finished and finished["reason"] == expected_reason
            and finished.get("source") == source and "replaces_seed" in finished
            and finished["replaces_seed"] == replaced, "wrong set disposition or replacement link")
    require(finished.get("initial_check") == {
        key: initial[key] for key in ("status", "reference_arm", "differing_arms", "digests")
    }, "set disposition does not match the pre-dispatch initial check")
    require(finished.get("dispatch") == {
        "expected_order": expected_order,
        "actual_order": pair_started,
        "starts": [{"arm": arm, "started_at_utc": starts[arm]} for arm in pair_started],
        "dispatched": True,
        "departure": None if pair_started == expected_order else "incomplete_pair_launch",
    }, "set disposition does not match observed pair dispatch")
    require(finished.get("triggering_arms") == ([fault_arm] if set_status == "technical_abort" else [])
            and finished.get("paused_arms") == ([fault_arm] if set_status == "paused" else []),
            "set disposition does not identify the expected fault")
    footers = finished.get("arms")
    require(isinstance(footers, dict) and set(footers) == set(arms)
            and all(isinstance(footer, dict) for footer in footers.values()),
            "set disposition does not retain all arm evidence")
    verified = {}
    digests = set()
    counts = Counter()
    for arm in arms:
        footer = footers[arm]
        if arm == fault_arm:
            expected = set_status
        elif set_status == "complete" or set_status == "technical_abort" and arm in DEEPSEEK_ARMS:
            expected = "complete"
        elif set_status == "paused" and arm in DEEPSEEK_ARMS and arm in starts:
            expected = ("interrupted", "complete")
        else:
            expected = "not_started"
        try:
            digest, status, steps, attempts, fallbacks, auc = _audit_arm(
                directory / f"{arm}.jsonl", task, seed, arm, scenario, initial_at,
                starts.get(arm), expected, footer,
            )
        except AuditError as exc:
            raise AuditError(f"{arm}: {exc}") from exc
        require(initial["digests"][arm] == digest, "pre-dispatch digest differs from replayed archive")
        digests.add(digest)
        pairing = ("retained" if set_status == "complete" else status
                   if status in {"technical_abort", "paused", "not_started"}
                   else "discarded_for_pairing")
        require(footer.get("pairing") == pairing, "arm has wrong paired disposition")
        if footer.get("ended_at_utc") is not None:
            require(_instant(footer["ended_at_utc"]) <= _instant(finished["at_utc"]),
                    "set completion precedes arm disposition")
        counts["arms_audited"] += 1
        counts["evaluated_search_steps"] += steps
        counts["stub_attempts"] += attempts
        counts["fallbacks"] += fallbacks
        if status != "complete":
            counts[f"{status}_arm_logs"] += 1
        elif set_status != "complete":
            counts["discarded_complete_arm_logs"] += 1
        if auc is not None:
            counts["arm_auc_checks"] += 1
            verified[arm] = auc
    require(len(digests) == 1, "initial archives do not match across arms")
    if set_status == "complete":
        require(set(verified) == set(arms), "a complete matched set lacks an arm AUC check")
        full, new, replacement = (
            (verified["D-U"][i] - verified["G-U"][i]) -
            (verified["D-M"][i] - verified["G-M"][i])
            for i in range(3)
        )
        _close(full, math.fsum((new, replacement)), "paired AUC decomposition failed")
        counts["matched_set_auc_checks"] += 1
    receipt = {key: value for key, value in finished.items() if key not in ("event", "task", "at_utc")}
    return receipt, digests.pop(), counts


def audit(root, *, expected_scenario=None):
    """Return only invariant checks and counts, never scores, curves, or estimates."""
    manifest_path = root / "batch-manifest.json"
    result_path = root / "batch-result.json"
    collection = root / "collection"
    require(not any(path.is_symlink() for path in (manifest_path, result_path, collection)),
            "symlink in batch evidence")
    manifest = read_record(manifest_path)
    require(not any(root.glob("deepseek-pricing-*")), "unexpected live pricing receipt in stub batch")
    scenario = manifest.get("stub_scenario")
    require(manifest.get("protocol") == PROTOCOL
            and manifest.get("mode") == "stub" and scenario in SCENARIOS
            and "registration_url" in manifest and manifest["registration_url"] is None
            and "technical_evidence" in manifest and manifest["technical_evidence"] is None,
            "manifest is not a nonconfirmatory stub batch")
    require(expected_scenario is None or expected_scenario == scenario,
            "manifest does not match requested stub scenario")
    planned = {task: list(BASE_SEEDS) for task in ARMS}
    reserves = {task: list(RESERVE_SEEDS) for task in ARMS}
    sequences = {task: {"planned": planned[task], "reserves": reserves[task],
                        "complete_sets_target": len(BASE_SEEDS)} for task in ARMS}
    require(_digest(manifest.get("sequences")) == _digest(sequences),
            "manifest does not declare the isolated, fixed stub seed schedule")
    schedule = _schedule(scenario)
    used_tasks = [task for task in ARMS if schedule[task]]
    _inventory(collection, ("collection.jsonl", "collection_summary.json", *used_tasks))
    for task in used_tasks:
        _inventory(collection / task, (str(seed) for seed, *_ in schedule[task]))
    journal = deque(read_ledger(collection / "collection.jsonl"))
    previous = _instant(manifest.get("batch_started_utc"))
    for event in journal:
        stamp = _instant(event.get("at_utc"))
        require(stamp >= previous, "collection journal timestamps are out of sequence")
        previous = stamp
    started = _take(journal, "collection_started")
    require(started.get("protocol") == PROTOCOL
            and _digest(started.get("planned")) == _digest(planned)
            and _digest(started.get("reserves")) == _digest(reserves)
            and started.get("target") == len(BASE_SEEDS) and started.get("search_steps") == SEARCH_STEPS,
            "collection journal does not use the fixed stub schedule")
    expected_tasks = {}
    task_reports = {}
    for task, entries in schedule.items():
        receipts = []
        archive_digests = set()
        totals = Counter()
        for seed, replaced, set_status, fault_arm in entries:
            try:
                receipt, digest, counts = _check_set(
                    collection, journal, scenario, task, seed, replaced, set_status, fault_arm,
                )
                require(digest not in archive_digests, "initial archive reused across stub seeds")
            except AuditError as exc:
                raise AuditError(f"{task}/{seed}: {exc}") from exc
            archive_digests.add(digest)
            receipts.append(receipt)
            totals.update(counts)
        complete = [receipt["seed"] for receipt in receipts if receipt["status"] == "complete"]
        consumed = [receipt["seed"] for receipt in receipts if receipt["source"] == "reserve"]
        status = "paused" if scenario == "pause" else (
            "complete" if len(complete) == len(BASE_SEEDS) else "incomplete"
        )
        descriptive_only = None if status == "paused" else status == "incomplete"
        expected_tasks[task] = {
            "status": status, "descriptive_only": descriptive_only,
            "complete_seeds": complete, "consumed_reserves": consumed, "sets": receipts,
        }
        task_reports[task] = {
            "status": status,
            "descriptive_only": descriptive_only,
            "attempted_sets": len(receipts),
            "complete_sets": len(complete),
            "technical_abort_sets": sum(row["status"] == "technical_abort" for row in receipts),
            "paused_sets": sum(row["status"] == "paused" for row in receipts),
            "reserves_used": len(consumed),
            "reserves_remaining": len(RESERVE_SEEDS) - len(consumed),
            **{name: totals[name] for name in (
                "arms_audited", "evaluated_search_steps", "stub_attempts", "fallbacks",
                "technical_abort_arm_logs", "paused_arm_logs", "interrupted_arm_logs",
                "not_started_arm_logs", "discarded_complete_arm_logs",
                "arm_auc_checks", "matched_set_auc_checks",
            )},
        }
    batch_status = {"baseline": "complete", "recovery": "incomplete", "pause": "paused"}[scenario]
    finished = _take(journal, "collection_finished")
    require(not journal and finished.get("status") == batch_status
            and finished.get("summary") == "collection_summary.json",
            "missing or inconsistent terminal collection receipt")
    expected = {"status": batch_status, "tasks": expected_tasks}
    summary = read_record(collection / "collection_summary.json")
    require(_digest(summary) == _digest(expected),
            "collection summary disagrees with audited counts, receipts, or descriptive-only status")
    require(_digest(read_record(result_path)) == _digest(summary),
            "batch result does not match audited collection summary")
    return {
        "audit_status": "passed", "scenario": scenario, "collection_status": batch_status,
        "transport": "stub-only in retained evidence", "tasks": task_reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory produced by the stub collection driver")
    parser.add_argument("--scenario", choices=SCENARIOS,
                        help="also require this expected stub scenario")
    args = parser.parse_args(argv)
    try:
        report = audit(args.output, expected_scenario=args.scenario)
    except AuditError as exc:
        report = {"audit_status": "failed", "diagnostic": str(exc)}
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        report = {"audit_status": "failed", "diagnostic": "malformed evidence records"}
    print(json.dumps(report, sort_keys=True))
    return 0 if report["audit_status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
