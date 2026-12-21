"""Freeze collection inputs and verify archived v4 preflight evidence offline."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
from datetime import datetime, timedelta
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from scripts import deepseek_selector_api as api
from scripts import run_deepseek_selector_check as check

ROOT = Path(__file__).resolve().parents[1]
LOCK = "scripts/requirements-phase4-linux-py312.lock"
PROTOCOL_SHA256 = "ec6bc1ca440744a3be30347a94e449f2f768dc278293dced2f7655d9d272c710"
COLLECTION_FILES = (
    "scripts/run_deepseek_selector_collection.py",
    "scripts/deepseek_selector_manifest.py",
    "worldspace/selector_followup/collection.py",
)
TECHNICAL_LAUNCHER = check.PORTABLE_SOURCES[0]
PORTABLE_FILES = check.PORTABLE_SOURCES[1:]
SHARED_RUNTIME = (
    "worldspace/selector_followup/tasks.py",
    "worldspace/selector_followup/search.py",
    "worldspace/nas201/archive.py",
    "worldspace/nas201/descriptors.py",
    "worldspace/nas201/emitters.py",
    "worldspace/nas201/evaluation.py",
    "worldspace/nas201/spec.py",
    "worldspace/nas201/table.py",
    "worldspace/illuminators/evaluation.py",
    "worldspace/illuminators/grid_neighbors.py",
    "worldspace/pcg/env.py",
)

_INPUT_DIGESTS = {
    "nas_table_sha256": check.NAS_TABLE_DIGEST,
    "nas_grid_sha256": "94ecb2ca2a0ebdd388549562de5ad85810bf5758824abb0da3003e7bd4069c73",
    "nas_metadata_sha256": "c9c93aec7c9416adcc0505d961e936bad6fea2ac06b862a5551304df40d06c6a",
}
_PINNED_PACKAGES = {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "pcg-benchmark": "0.1.0",
    "pydantic": "2.14.4",
    "pydantic_core": "2.50.5",
    "annotated-types": "0.8.0",
    "typing-inspection": "0.4.5",
    "typing_extensions": "4.16.0",
}
_TECHNICAL_ENV = ("python", "numpy", "scipy", "pcg-benchmark", "pcg_revision", "pydantic")
_REQUEST = {
    "endpoint": "https://api.deepseek.com/chat/completions",
    "expected_release": "deepseek-v4-pro-0813",
    "model": "deepseek-v4-pro",
    "max_tokens": 350,
    "stream": False,
    "temperature": 0.2,
    "thinking": {"type": "disabled"},
}
_BINARY_GRID = {"resolution": 10, "bounds": [[0, math.log1p(196)], [0, 1]], "row_major": True}
_TOKENS = (
    "prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens", "reasoning_tokens",
)
_INVALID_COMPLETIONS = {
    "refusal", "missing_content", "content_too_large", "invalid_json",
    "invalid_genotype", "non_stop_finish",
}


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        raise ValueError("A required manifest input could not be read.") from None


def _same(actual, expected):
    # Unlike normal equality, JSON distinguishes booleans from integers.
    return check.canonical(actual) == check.canonical(expected)


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("A required committed Git revision or source is unavailable.") from None


def _committed_file_sha(revision, name):
    digest = _sha(_git("show", f"{revision}:{name}"))
    _need(_file_sha(ROOT / name) == digest, "Working runtime source does not match the frozen Git commit.")
    return digest


def _environment():
    python = platform.python_version()
    implementation = platform.python_implementation()
    _need((implementation, python) == ("CPython", "3.12.3"), "Pinned CPython 3.12.3 is required.")
    installed = {"python": python, "python_implementation": implementation}
    for package, expected in _PINNED_PACKAGES.items():
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = None
        _need(actual == expected, f"Pinned {package} {expected} is required.")
        installed[package] = actual
    try:
        provenance = json.loads(distribution("pcg-benchmark").read_text("direct_url.json") or "{}")
        revision = provenance["vcs_info"]["commit_id"]
    except (KeyError, TypeError, ValueError, OSError):
        revision = None
    _need(revision == check.PCG_COMMIT, "Pinned PCG Benchmark Git revision is required.")
    installed["pcg_revision"] = revision
    return installed


def _technical_plan(nas_table, nas_grid):
    from worldspace.selector_followup.search import initial_digest, initialize
    from worldspace.selector_followup.tasks import load_tasks

    parents = {}
    for name, task in load_tasks(nas_table, nas_grid).items():
        archive = initialize(task, check.SEED).archive
        parents[name] = {
            "initial_digest": initial_digest(archive),
            "elites": [
                {"cell": cell, "parent_id": elite.id, "genotype": elite.genotype}
                for cell, elite in sorted(archive.items())
            ],
        }
    return {"protocol": check.PROTOCOL, "seed": check.SEED,
            "slots_per_task": check.SLOTS, "parents": parents}


def _freeze_sequences(sequences):
    """Keep schedule structure and integer seeds only, never free-form values."""
    names = {"nas", "binary", "planned", "primary", "reserve", "reserves", "seeds",
             "initial", "start", "stop", "end", "complete_sets_target"}

    def freeze(value):
        if type(value) is int and 0 <= value < 2**32:
            return value
        if isinstance(value, (list, tuple, range)):
            return [freeze(item) for item in value]
        if isinstance(value, dict) and set(value) <= names:
            return {key: freeze(value[key]) for key in sorted(value)}
        raise ValueError("Seed sequences must contain only named integer seed schedules.")

    _need(isinstance(sequences, dict), "Seed sequences must be an object.")
    return freeze(sequences)


def build_manifest(nas_table: Path, nas_grid: Path, *, mode: str, sequences: dict) -> dict:
    """Return a deterministic manifest, without access to API or OSF credentials."""
    _need(mode in ("stub", "collect"), "Manifest mode must be stub or collect.")
    revision = _git("rev-parse", "--verify", "HEAD").decode("ascii").strip()
    _need(not _git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=none"),
          "Commit all tracked changes before freezing the collection manifest.")
    collection_files = {name: _committed_file_sha(revision, name) for name in COLLECTION_FILES}
    nas_metadata = nas_table.with_suffix(".meta.json")
    inputs = {
        "nas_table_sha256": _file_sha(nas_table),
        "nas_grid_sha256": _file_sha(nas_grid),
        "nas_metadata_sha256": _file_sha(nas_metadata),
    }
    _need(inputs == _INPUT_DIGESTS, "NAS table, metadata, or frozen grid digest does not match v4.")
    env = _environment()
    request = check.request_config()
    _need(_same(request, _REQUEST) and api._ATTEMPTS == 3,
          "DeepSeek request or retry settings differ from v4.")
    binary_grid = json.loads(check.canonical(_BINARY_GRID))
    plan = _technical_plan(nas_table, nas_grid)
    return {
        "protocol": check.PROTOCOL,
        "protocol_sha256": PROTOCOL_SHA256,
        "status": "frozen",
        "mode": mode,
        "revision": revision,
        "collection_files": collection_files,
        "sequences": _freeze_sequences(sequences),
        "request": request,
        "max_attempts_per_slot": 3,
        **inputs,
        "binary_grid": binary_grid,
        "binary_grid_sha256": _sha(check.canonical(binary_grid).encode()),
        "environment": env,
        "environment_lock_sha256": _committed_file_sha(revision, LOCK),
        "portable_files": {name: _committed_file_sha(revision, name) for name in PORTABLE_FILES},
        "shared_runtime_files": {name: _committed_file_sha(revision, name) for name in SHARED_RUNTIME},
        "technical_plan_sha256": _sha((check.canonical(plan) + "\n").encode()),
    }


def registration_url(value: str) -> str:
    """Normalize an OSF GUID URL, not proof it is an active registration."""
    match = re.fullmatch(r"https://osf\.io/([a-z0-9]{5})/?", value) if isinstance(value, str) else None
    _need(match, "An HTTPS OSF GUID registration URL is required; draft URLs are not accepted.")
    return f"https://osf.io/{match[1]}/"


def _object(raw):
    def pairs(items):
        obj = dict(items)
        _need(len(obj) == len(items), "Duplicate keys in technical evidence.")
        return obj

    def finite(number):
        result = float(number)
        _need(math.isfinite(result), "Nonfinite number in technical evidence.")
        return result

    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_float=finite,
                         parse_constant=finite)
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON in technical evidence.") from None
    _need(isinstance(obj, dict), "Technical evidence records must be JSON objects.")
    return obj


def _utc(value):
    _need(isinstance(value, str) and re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", value,
    ), "Missing or invalid UTC timestamp in technical evidence.")
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError("Invalid UTC timestamp in technical evidence.") from None
    _need(result.utcoffset() == timedelta(0), "Technical evidence timestamps must be UTC.")
    return result


def _read(zip_file, name, limit):
    try:
        member = zip_file.getinfo(name)
        _need(not member.is_dir() and member.file_size <= limit,
              "Unexpected technical evidence file size or type.")
        return zip_file.read(member)
    except (KeyError, OSError, RuntimeError, BadZipFile, NotImplementedError):
        raise ValueError("Required file is missing or unreadable in technical evidence.") from None


def _prepared(zip_file, manifest):
    prepared = _object(_read(zip_file, "offline/manifest.json", 16_384))
    live = _object(_read(zip_file, "live/live-manifest.json", 16_384))
    keys = (_INPUT_DIGESTS.keys() | {
        "protocol", "request", "environment_lock_sha256", "binary_grid", "binary_grid_sha256",
    })
    _need(all(key in prepared and _same(prepared[key], manifest[key]) for key in keys),
          "Technical evidence does not match the frozen protocol, request, environment lock or task inputs.")
    env = manifest["environment"]
    _need(_same(prepared.get("offline_environment"), {key: env[key] for key in _TECHNICAL_ENV})
          and live.get("live_python") == env["python"],
          "Technical evidence does not match the pinned runtime versions.")
    _need(live.get("protocol") == check.PROTOCOL and live.get("min_valid_per_task") == check.MIN_VALID
          and _same(live.get("prepared_manifest"), prepared),
          "Live technical manifest does not match the offline preparation.")
    started = _utc(live.get("started_utc"))
    _need(_utc(prepared.get("created_utc")) <= started,
          "Technical live run predates offline preparation.")
    technical_revision = prepared.get("revision")
    _need(isinstance(technical_revision, str) and re.fullmatch(r"[a-f0-9]{40}", technical_revision),
          "Technical preparation lacks a valid Git revision.")
    files = prepared.get("portable_files")
    _need(isinstance(files, dict) and set(files) == {*PORTABLE_FILES, TECHNICAL_LAUNCHER}
          and all(files[name] == manifest["portable_files"][name] for name in PORTABLE_FILES),
          "Technical evidence does not match the exact prompt bytes or shared API implementation.")
    # Only code shared with the technical run must agree. The full collection
    # launcher and its enclosing commit were not part of that run.
    for name, digest in {
        **files, **manifest["shared_runtime_files"], LOCK: manifest["environment_lock_sha256"],
    }.items():
        _need(digest == _sha(_git("show", f"{technical_revision}:{name}")),
              "Shared runtime or sealed technical sources differ from the technical Git revision.")
    plan_bytes = _read(zip_file, "offline/technical-plan.json", 32_768)
    _need(_sha(plan_bytes) == prepared.get("plan_sha256") == manifest["technical_plan_sha256"],
          "Technical parent plan does not match the frozen seed-305901 initializer.")
    offline_check = _read(zip_file, "offline/offline-check.json", 32_768)
    _need(_sha(offline_check) == prepared.get("offline_check_sha256"),
          "Archived offline check digest does not match the prepared manifest.")
    return technical_revision, started, _object(plan_bytes)


def _mapping(zip_file, live_start):
    candidates = [
        name for name in zip_file.namelist()
        if re.fullmatch(r"live/deepseek-pricing-\d{8}T\d{6}\.\d{6}Z\.json", name)
    ]
    _need(len(candidates) == 1, "Exactly one dated provider mapping is required.")
    metadata_file = candidates[0]
    mapping = _object(_read(zip_file, metadata_file, 16_384))
    fetched = _utc(mapping.get("fetched_at_utc"))
    stem = f"deepseek-pricing-{fetched.strftime('%Y%m%dT%H%M%S.%fZ')}"
    _need(fetched >= live_start and metadata_file == f"live/{stem}.json"
          and mapping.get("html_file") == f"{stem}.html"
          and mapping.get("url") == api.PRICING_URL and mapping.get("alias") == api.MODEL
          and mapping.get("verified") is True,
          "Provider mapping is not a verified, dated first-party pricing snapshot.")
    html = _read(zip_file, f"live/{stem}.html", 2_097_152)
    _need(_sha(html) == mapping.get("sha256"), "Archived provider mapping digest does not match.")
    try:
        release = api._documented_release(html)
    except (ValueError, TypeError):
        raise ValueError("Archived pricing HTML does not verify the provider mapping.") from None
    _need(release.casefold() == api.EXPECTED_RELEASE and mapping.get("release") == release,
          "Archived mapping does not identify the expected DeepSeek release.")
    return fetched, {"alias": api.MODEL, "release": release, "sha256": _sha(html),
                     "fetched_at_utc": fetched.isoformat(), "url": api.PRICING_URL}


def _check_attempt(row, previous_end, fingerprint):
    started, ended = _utc(row.get("started_at_utc")), _utc(row.get("ended_at_utc"))
    _need(previous_end <= started <= ended and type(row.get("elapsed_ms")) is int
          and row["elapsed_ms"] >= 0, "Invalid timing in technical attempt ledger.")
    responded, valid, usage, details = (row.get(key) for key in (
        "model_response", "schema_valid", "usage_available", "reasoning_details_available",
    ))
    _need(all(type(flag) is bool for flag in (responded, valid, usage, details)),
          "Missing or invalid technical attempt flags.")
    _need("pause_reason" in row and row["pause_reason"] is None
          and row.get("reasoning_content_present") is False,
          "Technical attempt was paused or contradicted non-thinking mode.")
    status = row.get("http_status")
    _need("http_status" in row and (status is None or (
        type(status) is int and 100 <= status <= 599 and status not in (401, 402, 403)
    )) and (not responded or (status is not None and 200 <= status < 300)),
          "Invalid HTTP or completion status in technical attempt ledger.")
    schema_status = row.get("schema_status")
    _need((valid and responded and schema_status == "valid" and row.get("finish_reason") == "stop")
          or (not valid and (
              schema_status in _INVALID_COMPLETIONS if responded else schema_status == "no_model_response"
          )), "Inconsistent response or schema status in technical attempt ledger.")
    model = row.get("model")
    model_check = {api.MODEL: "alias_only", api.EXPECTED_RELEASE: "expected_release"}.get(
        model.casefold() if isinstance(model, str) else None,
    )
    _need(("model" in row and model is None and not responded and row.get("model_check") == "missing")
          or (model_check is not None and row.get("model_check") == model_check),
          "Conflicting or missing model release in technical attempt ledger.")
    backend = row.get("system_fingerprint")
    expected_check = "missing" if backend is None else (
        "first_observed" if fingerprint is None else "unchanged"
    )
    _need("system_fingerprint" in row and (backend is None or (
        isinstance(backend, str) and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", backend)
        and (fingerprint is None or fingerprint == backend)
    )) and row.get("fingerprint_check") == expected_check,
          "Unverified or changed backend fingerprint in technical attempt ledger.")
    _need(set(_TOKENS) <= row.keys(), "Technical attempt token fields are missing.")
    tokens = {name: row[name] for name in _TOKENS}
    _need(all(count is None or (type(count) is int and count >= 0) for count in tokens.values())
          and _same(row.get("token_availability"), {key: val is not None for key, val in tokens.items()})
          and (usage or (not details and all(count is None for count in tokens.values())))
          and (tokens["reasoning_tokens"] is None or (details and tokens["reasoning_tokens"] == 0)),
          "Technical attempt usage is inconsistent or contradicts non-thinking mode.")
    return ended, backend if backend is not None else fingerprint, responded, valid, usage


def _check_ledger(raw, plan, mapping_fetched):
    rows = iter(map(_object, raw.splitlines()))
    previous_end, fingerprint = mapping_fetched, None
    tasks = {}
    for task in check.TASK_NAMES:
        elites = plan["parents"][task]["elites"]
        counts = {"valid": 0, "slots": check.SLOTS, "attempts": 0, "attempts_with_usage": 0,
                  "unique_initial_elites": len(elites)}
        for slot in range(1, check.SLOTS + 1):
            parent = elites[(slot - 1) % len(elites)]
            tags = {"task": task, "seed": check.SEED, "slot": slot,
                    "cell": parent["cell"], "parent_id": parent["parent_id"]}

            def read_row():
                row = next(rows, None)
                _need(row is not None and all(_same(row.get(key), val) for key, val in tags.items()),
                      "Technical ledger has a missing, out-of-order, or incorrectly scheduled slot.")
                return row

            row = read_row()
            _need(row.get("event") == "slot_started", "Missing technical slot start.")
            started = _utc(row.get("started_utc"))
            _need(started >= previous_end, "Technical slots are not in chronological order.")
            previous_end = started
            attempts = responses = 0
            valid = False
            row = read_row()
            while row.get("event") == "attempt":
                attempts += 1
                _need(attempts <= 3 and not valid and _same(row.get("attempt"), attempts),
                      "Technical slot exceeded or did not follow the retry policy.")
                previous_end, fingerprint, responded, valid, usage = _check_attempt(
                    row, previous_end, fingerprint,
                )
                responses += responded
                counts["attempts_with_usage"] += usage
                row = read_row()
            _need(row.get("event") == "slot_outcome" and (attempts == 3 or (valid and attempts >= 1))
                  and _same(row.get("attempts"), attempts) and _same(row.get("model_responses"), responses)
                  and row.get("schema_valid") is valid and row.get("fallback_applied") is False,
                  "Technical slot outcome does not agree with the recorded attempts.")
            ended = _utc(row.get("ended_utc"))
            _need(ended >= previous_end, "Technical slot outcome precedes its final attempt.")
            previous_end = ended
            counts["attempts"] += attempts
            counts["valid"] += valid
        counts["passed"] = counts["valid"] >= check.MIN_VALID
        tasks[task] = counts
    _need(next(rows, None) is None, "Technical ledger contains extra slots or attempts.")
    return tasks


def validate_evidence(archive: Path, manifest: dict) -> dict:
    """Verify a sealed offline/live ZIP and return only safe provenance and counts."""
    _need(manifest.get("protocol") == check.PROTOCOL, "Not a v4 collection manifest.")
    try:
        with archive.open("rb") as stream:
            archive_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with ZipFile(stream) as evidence:
                names = evidence.namelist()
                _need(len(set(names)) == len(names), "Duplicate file names in technical evidence.")
                technical_revision, started, plan = _prepared(evidence, manifest)
                fetched, mapping = _mapping(evidence, started)
                raw_ledger = _read(evidence, "live/technical-check.jsonl", 1_048_576)
                tasks = _check_ledger(raw_ledger, plan, fetched)
                result = _object(_read(evidence, "live/result.json", 16_384))
    except (OSError, BadZipFile):
        raise ValueError("Technical evidence must be a readable ZIP archive.") from None
    except (KeyError, TypeError, RecursionError):
        raise ValueError("Technical evidence or manifest contains malformed fields.") from None
    _need(all(task["passed"] for task in tasks.values())
          and _same(result, {"status": "passed", "tasks": tasks}),
          "Technical result does not agree with the ledger or misses the per-task 19/20 threshold.")
    return {
        "status": "passed",
        "archive_sha256": archive_sha256,
        "technical_revision": technical_revision,
        "plan_sha256": manifest["technical_plan_sha256"],
        "ledger_sha256": _sha(raw_ledger),
        "mapping": mapping,
        "tasks": tasks,
    }
