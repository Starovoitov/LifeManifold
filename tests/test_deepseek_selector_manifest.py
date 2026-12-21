import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts import deepseek_selector_manifest as freeze


_CURRENT_REV = "ab" * 20
_TECHNICAL_REV = "cd" * 20
_NAS_TABLE = "nas201_compact_cifar10_valid.jsonl"
_NAS_GRID = "nas201_bin_edges.json"
_UTC = "2026-12-21T04:30:24.120372+00:00"
_MAPPING = "live/deepseek-pricing-20261221T043024.120372Z"
_HTML = b"""<table>
<tr><th>Model</th><td>deepseek-v4-pro</td></tr>
<tr><th>Model Version</th><td>DeepSeek-V4-Pro-0813</td></tr>
</table>"""
_SEQUENCES = {
    name: {"planned": [305951], "reserves": [305971], "complete_sets_target": 1}
    for name in freeze.check.TASK_NAMES
}


def _encoded(value):
    return (freeze.check.canonical(value) + "\n").encode()


def _plan():
    return {
        "protocol": freeze.check.PROTOCOL,
        "seed": freeze.check.SEED,
        "slots_per_task": freeze.check.SLOTS,
        "parents": {
            task: {"initial_digest": freeze._sha(task.encode()), "elites": [
                {"cell": 1, "parent_id": "first", "genotype": genotype},
                {"cell": 3, "parent_id": "second", "genotype": genotype},
            ]}
            for task, genotype in (
                ("nas", {"ops": ["none"] * 6}),
                ("binary", {"rows": ["0" * 14] * 14}),
            )
        },
    }


class _Client:
    """Synthetic formal ledger with optional exhausted invalid slots; never sends HTTP."""

    def __init__(self, fail_nas, fail_binary):
        self.failures = {"nas": fail_nas, "binary": fail_binary}
        self.slots = {"nas": 0, "binary": 0}
        self.first = True

    def propose(self, task, parent, log):
        self.slots[task] += 1
        valid = self.slots[task] > self.failures[task]
        attempts = 1 if valid else 3
        for attempt in range(1, attempts + 1):
            counts = {name: None if name == "reasoning_tokens" else 2 for name in freeze._TOKENS}
            log({
                **counts,
                "attempt": attempt, "started_at_utc": _UTC, "ended_at_utc": _UTC, "elapsed_ms": 0,
                "model_response": True, "schema_valid": valid, "http_status": 200,
                "finish_reason": "stop", "schema_status": "valid" if valid else "invalid_genotype",
                "model": freeze.api.MODEL, "model_check": "alias_only",
                "system_fingerprint": "backend_1",
                "fingerprint_check": "first_observed" if self.first else "unchanged",
                "pause_reason": None, "reasoning_content_present": False,
                "usage_available": True, "reasoning_details_available": False,
                "token_availability": {name: value is not None for name, value in counts.items()},
            })
            self.first = False
        return freeze.api.Proposal(parent if valid else None, None, attempts, attempts)


class DeepSeekManifestTest(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(self.temp)
        self.table = self.folder / _NAS_TABLE
        self.grid = self.folder / _NAS_GRID
        self.archive = self.folder / "technical.zip"
        self.plan = _plan()
        self.git = self.enterContext(patch.object(freeze, "_git", side_effect=self._git))
        self.enterContext(patch.object(freeze, "_file_sha", side_effect=self._file_sha))
        self.enterContext(patch.object(freeze, "_technical_plan", return_value=self.plan))
        self.env = {
            **freeze._PINNED_PACKAGES, "python": "3.12.3", "python_implementation": "CPython",
            "pcg_revision": freeze.check.PCG_COMMIT,
        }
        self.enterContext(patch.object(freeze, "_environment", return_value=self.env))
        self.manifest = self.build()

    def _git(self, *args):
        if args[0] == "status":
            self.assertIn("--untracked-files=no", args)
            return b""
        if args[0] == "rev-parse":
            return _CURRENT_REV.encode() + b"\n"
        self.assertEqual(args[0], "show")
        revision, source = args[1].split(":", 1)
        self.assertIn(revision, (_CURRENT_REV, _TECHNICAL_REV))
        if source in freeze.COLLECTION_FILES:
            self.assertEqual(revision, _CURRENT_REV)
        return source.encode()

    def _file_sha(self, path):
        if path.name == _NAS_TABLE:
            return freeze._INPUT_DIGESTS["nas_table_sha256"]
        if path.name == _NAS_GRID:
            return freeze._INPUT_DIGESTS["nas_grid_sha256"]
        if path.name == self.table.with_suffix(".meta.json").name:
            return freeze._INPUT_DIGESTS["nas_metadata_sha256"]
        return freeze._sha(str(path.relative_to(freeze.ROOT)).encode())

    def build(self, mode="collect", sequences=None):
        return freeze.build_manifest(self.table, self.grid, mode=mode,
                                     sequences=_SEQUENCES if sequences is None else sequences)

    def _files(self, fail_nas=0, fail_binary=0):
        offline = _encoded({"fixture": "offline"})
        plan = _encoded(self.plan)
        manifest_keys = (*freeze._INPUT_DIGESTS, "protocol", "request", "binary_grid",
                         "binary_grid_sha256", "environment_lock_sha256")
        prepared = {
            **{name: self.manifest[name] for name in manifest_keys},
            "revision": _TECHNICAL_REV, "created_utc": _UTC,
            "plan_sha256": freeze._sha(plan), "offline_check_sha256": freeze._sha(offline),
            "offline_environment": {key: self.env[key] for key in freeze._TECHNICAL_ENV},
            "portable_files": {
                **self.manifest["portable_files"],
                freeze.TECHNICAL_LAUNCHER: freeze._sha(freeze.TECHNICAL_LAUNCHER.encode()),
            },
        }
        live = {
            "protocol": freeze.check.PROTOCOL, "prepared_manifest": prepared,
            "live_python": "3.12.3", "min_valid_per_task": 19, "started_utc": _UTC,
        }
        rows = []
        with patch.object(freeze.check, "utc_now", return_value=_UTC):
            tasks = freeze.check.run_technical(self.plan, _Client(fail_nas, fail_binary), rows.append)
        return {
            "offline/manifest.json": _encoded(prepared),
            "offline/offline-check.json": offline,
            "offline/technical-plan.json": plan,
            "live/live-manifest.json": _encoded(live),
            "live/result.json": _encoded({"status": "passed", "tasks": tasks}),
            "live/technical-check.jsonl": b"".join(map(_encoded, rows)),
            _MAPPING + ".html": _HTML,
            _MAPPING + ".json": _encoded({
                "alias": freeze.api.MODEL, "release": "DeepSeek-V4-Pro-0813",
                "url": freeze.api.PRICING_URL, "verified": True, "fetched_at_utc": _UTC,
                "sha256": freeze._sha(_HTML), "html_file": _MAPPING.split("/")[-1] + ".html",
            }),
        }

    def _validate(self, files, manifest=None):
        with ZipFile(self.archive, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        return freeze.validate_evidence(self.archive, self.manifest if manifest is None else manifest)

    def test_manifest_is_deterministic_and_does_not_expose_paths_or_credentials(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "not-for-output"}):
            self.assertEqual(self.manifest, self.build())
        self.assertEqual(self.manifest["sequences"], _SEQUENCES)
        self.assertEqual(self.manifest["revision"], _CURRENT_REV)
        self.assertEqual(self.manifest["protocol_sha256"], freeze.PROTOCOL_SHA256)
        self.assertEqual(set(self.manifest["collection_files"]), set(freeze.COLLECTION_FILES))
        self.assertEqual(self.manifest["environment"]["python_implementation"], "CPython")
        self.assertEqual(self.manifest["request"], freeze._REQUEST)
        self.assertEqual(set(self.manifest["portable_files"]), set(freeze.PORTABLE_FILES))
        self.assertNotIn("not-for-output", json.dumps(self.manifest))
        self.assertNotIn(str(self.folder), json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "integer seed schedules"):
            self.build(sequences={"nas": {"planned": ["not-for-output"]}})

    def test_tracks_cleanliness_and_checks_frozen_inputs_by_content(self):
        self.assertEqual(self.build(mode="collect")["mode"], "collect")
        self.assertEqual(self.build(mode="stub")["mode"], "stub")
        for path in (self.table, self.table.with_suffix(".meta.json"), self.grid):
            with self.subTest(path=path.name):
                def changed(candidate):
                    return "0" * 64 if candidate == path else self._file_sha(candidate)

                with patch.object(freeze, "_file_sha", side_effect=changed):
                    with self.assertRaisesRegex(ValueError, "frozen grid digest"):
                        self.build()
        self.git.side_effect = lambda *args: b"M file" if args[0] == "status" else self._git(*args)
        with self.assertRaisesRegex(ValueError, "Commit all tracked changes"):
            self.build()

    def test_collection_sources_must_exist_at_head_and_match_disk(self):
        source = freeze.COLLECTION_FILES[0]

        def case(*args):
            if args == ("show", f"{_CURRENT_REV}:{source}"):
                raise ValueError("A required committed Git revision or source is unavailable.")
            return self._git(*args)

        self.git.side_effect = case
        with self.assertRaisesRegex(ValueError, "committed Git revision or source"):
            self.build()
        self.git.side_effect = self._git

        def changed(path):
            return "0" * 64 if path == freeze.ROOT / source else self._file_sha(path)

        with patch.object(freeze, "_file_sha", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "does not match the frozen Git commit"):
                self.build()

    def test_good_evidence_accepts_different_launcher_revision_and_threshold(self):
        report = self._validate(self._files(fail_nas=1))
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["technical_revision"], _TECHNICAL_REV)
        self.assertEqual(report["tasks"]["nas"]["valid"], 19)
        self.assertEqual(report["tasks"]["nas"]["attempts"], 22)
        self.assertEqual(report["tasks"]["binary"]["valid"], 20)
        self.assertEqual(report["mapping"]["release"], "DeepSeek-V4-Pro-0813")
        self.assertEqual(report["archive_sha256"], freeze._sha(self.archive.read_bytes()))
        self.assertNotIn("backend_1", json.dumps(report))
        with self.assertRaisesRegex(ValueError, "19/20"):
            self._validate(self._files(fail_binary=2))

    def test_manifest_environment_and_shared_runtime_must_match(self):
        for field, key in (
            ("environment", "numpy"),
            ("request", "max_tokens"),
            ("portable_files", freeze.PORTABLE_FILES[-1]),
            ("shared_runtime_files", freeze.SHARED_RUNTIME[-1]),
        ):
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                manifest[field][key] = "mismatch"
                with self.assertRaisesRegex(ValueError, "Technical evidence|Shared runtime"):
                    self._validate(self._files(), manifest)

    def test_digests_and_archived_provider_mapping_must_match(self):
        for name, regex in (
            ("offline/technical-plan.json", "parent plan"),
            ("offline/offline-check.json", "offline check digest"),
            (_MAPPING + ".html", "mapping digest"),
        ):
            with self.subTest(name=name):
                files = self._files()
                files[name] += b" "
                with self.assertRaisesRegex(ValueError, regex):
                    self._validate(files)
        files = self._files()
        files[_MAPPING + ".html"] = _HTML.replace(b"Pro-0813", b"Pro-other")
        mapping = json.loads(files[_MAPPING + ".json"])
        mapping["sha256"] = freeze._sha(files[_MAPPING + ".html"])
        files[_MAPPING + ".json"] = _encoded(mapping)
        with self.assertRaisesRegex(ValueError, "expected DeepSeek release"):
            self._validate(files)

    def test_ledger_contradictions_are_rejected(self):
        ledger = "live/technical-check.jsonl"
        for index, field, value, regex in (
            (0, "seed", 7, "incorrectly scheduled"),
            (0, "parent_id", "not-the-frozen-parent", "incorrectly scheduled"),
            (1, "attempt", True, "retry policy"),
            (1, "reasoning_content_present", True, "non-thinking"),
            (1, "reasoning_tokens", 1, "non-thinking"),
            (1, "usage_available", False, "usage"),
            (1, "model", "deepseek-v4-pro-other", "model release"),
            (2, "model_responses", 0, "slot outcome"),
            (4, "system_fingerprint", "backend_changed", "backend fingerprint"),
        ):
            with self.subTest(field=field):
                files = self._files()
                rows = list(map(json.loads, files[ledger].splitlines()))
                rows[index][field] = value
                files[ledger] = b"".join(map(_encoded, rows))
                with self.assertRaisesRegex(ValueError, regex):
                    self._validate(files)

    def test_missing_and_extra_slots_duplicate_keys_and_result_mismatch(self):
        ledger = "live/technical-check.jsonl"
        files = self._files()
        full = files[ledger]
        for contents, regex in (
            (b"\n".join(full.splitlines()[:-1]), "missing"),
            (full + full.splitlines()[0] + b"\n", "extra"),
            (full.replace(b'"cell":1,', b'"cell":1,"cell":1,', 1), "Invalid JSON"),
        ):
            with self.subTest(regex=regex):
                with self.assertRaisesRegex(ValueError, regex):
                    self._validate({**files, ledger: contents})
        result = json.loads(files["live/result.json"])
        result["tasks"]["binary"]["attempts_with_usage"] -= 1
        with self.assertRaisesRegex(ValueError, "result does not agree"):
            self._validate({**files, "live/result.json": _encoded(result)})

    def test_registration_url_only_accepts_direct_https_guid(self):
        self.assertEqual(freeze.registration_url("https://osf.io/8jaxy"), "https://osf.io/8jaxy/")
        for value in (
            "https://osf.io/8jaxy/registrations/drafts/abcd",
            "https://osf.io/registries/drafts",
            "https://osf.io/8jaxy?view_only=token",
            "https://osf.io/8jaxy#draft",
            "http://osf.io/8jaxy",
            "https://osf.io.evil.example/8jaxy",
            "https://secret@osf.io/8jaxy",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                freeze.registration_url(value)


if __name__ == "__main__":
    unittest.main()
