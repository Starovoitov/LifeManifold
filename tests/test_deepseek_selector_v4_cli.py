"""Exercise the sealed-input analyzer with generated ledgers only."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from scripts import analyze_deepseek_selector_v4 as cli
from scripts import deepseek_selector_v4_stats as stats
from scripts.deepseek_selector_api import Proposal
from worldspace.selector_followup import collection


def _json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sums(payload):
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(payload.items())).encode()


class FixtureTask:
    resolution = 2

    def __init__(self, name):
        self.name = name

    def _genotype(self, bit):
        if self.name == "binary":
            return {"rows": [str(bit) + "0" * 13, *["0" * 14] * 13]}
        return {"ops": ["skip_connect" if bit else "none", *["none"] * 5]}

    def _bit(self, genotype):
        if self.name == "binary":
            return int(genotype["rows"][0][0])
        return int(genotype["ops"][0] == "skip_connect")

    def random(self, rng):
        return self._genotype(int(rng.integers(0, 2)))

    def mutate(self, parent, _rng):
        return self._genotype(1 - self._bit(parent))

    def evaluate(self, genotype):
        bit = self._bit(genotype)
        return bit, (bit + 1) / 2, (float(bit), 0.0)


def _propose_for(task, seed, arm):
    step = 0

    def propose(_, parent, emit):
        nonlocal step
        step += 1
        abort = task == "binary" and seed in cli.PLANNED[:6] and arm == "D-M" and step == 2
        fallback = task == "nas" and seed == cli.PLANNED[0] and arm == "D-U" and step == 1
        tries = 3 if abort or fallback else 1
        for i in range(1, tries + 1):
            now = collection._now()
            emit({
                "attempt": i, "started_at_utc": now, "ended_at_utc": now, "elapsed_ms": 1,
                "http_status": 429 if abort else 200, "exception_class": "HTTPError" if abort else None,
                "model_response": not abort, "finish_reason": None if abort else "stop",
                "schema_valid": not (abort or fallback),
                "schema_status": "no_model_response" if abort else "invalid_genotype" if fallback else "valid",
                "model": None if abort else "deepseek-v4-pro",
                "model_check": "missing" if abort else "alias_only", "system_fingerprint": None,
                "fingerprint_check": "missing", "pause_reason": None, "reasoning_content_present": False,
                "usage_available": not abort, "reasoning_details_available": False,
                "prompt_tokens": None if abort else 6, "completion_tokens": None if abort else 2,
                "total_tokens": None if abort else 8, "prompt_cache_hit_tokens": None if abort else 1,
                "prompt_cache_miss_tokens": None if abort else 5, "reasoning_tokens": None,
                "token_availability": {key: not abort and key != "reasoning_tokens" for key in (
                    "prompt_tokens", "completion_tokens", "total_tokens",
                    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "reasoning_tokens",
                )},
            })
        return Proposal(None if abort or fallback else parent, parent, tries, 0 if abort else tries)

    return propose


def _pricing():
    # Model column 3, with category and rate-tier labels to its left in price rows.
    rows = ["<tr><th colspan='3'>Model</th><td>deepseek-v4-pro</td></tr>",
            "<tr><th colspan='3'>Model Version</th><td>DeepSeek-V4-Pro-0813</td></tr>"]
    for label in ("1M Input Tokens (Cache Hit)", "1M Input Tokens (Cache Miss)", "1M Output Tokens"):
        for tier, value in (("Peak", "$2.00"), ("Off-Peak", "$1.00")):
            rows.append(f"<tr><td>Pricing</td><td>{label}</td><td>{tier}</td><td>{value}</td></tr>")
    return ("<table>" + "".join(rows) + "</table><p>Peak hours are 01:00–04:00 and 06:00–10:00 UTC, "
            "Monday through Friday, excluding Chinese public holidays. All other hours are off-peak, "
            "including weekends and Chinese public holidays in full.</p>").encode()


class SealedCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        collection_dir = cls.root / "collection-fixture"
        with patch.object(collection.os, "fsync", return_value=None):
            cls.result = collection.run_collection(
                {name: FixtureTask(name) for name in cli.ARMS}, collection_dir,
                _propose_for, planned=cli.PLANNED, reserves=cli.RESERVES,
            )
        cls.payload = {
            cli.COLLECTION + path.relative_to(collection_dir).as_posix(): path.read_bytes()
            for path in collection_dir.rglob("*.json*")
        }
        cls.payload.update({
            cli.PROTOCOL_FILE: b"synthetic protocol document\n",
            cli.EVIDENCE_FILE: b"synthetic technical evidence bytes\n",
            cli.FREEZER_FILE: b"# fixture freezer\n",
            cli.RESULT: _json(cls.result),
        })
        manifest = {
            "protocol": cli.PROTOCOL, "protocol_sha256": _sha(cls.payload[cli.PROTOCOL_FILE]),
            "status": "frozen", "mode": "collect", "stub_scenario": None, "revision": "0" * 40,
            "registration_url": "https://osf.io/xxxxx/", "environment": stats.VERSIONS,
            "technical_evidence": {"archive_sha256": _sha(cls.payload[cli.EVIDENCE_FILE])},
            "batch_started_utc": "2026-01-01T00:00:00+00:00",
            "sequences": {
                task: {"planned": cli.PLANNED, "reserves": cli.RESERVES,
                       "complete_sets_target": cli.TARGET} for task in cli.ARMS
            },
        }
        cls.payload[cli.MANIFEST] = _json(manifest)
        pricing_stem = "deepseek-pricing-20260101T000000.000000Z"
        cls.payload[f"batch/{pricing_stem}.html"] = html = _pricing()
        cls.payload[f"batch/{pricing_stem}.json"] = _json({
            "url": "https://api-docs.deepseek.com/quick_start/pricing/",
            "fetched_at_utc": "2026-01-01T00:00:00+00:00", "html_file": f"{pricing_stem}.html",
            "alias": "deepseek-v4-pro", "release": "DeepSeek-V4-Pro-0813",
            "verified": True, "sha256": _sha(html),
        })
        end = json.loads(cls.payload[cli.JOURNAL].splitlines()[-1])
        cls.audit = _json({
            "status": "passed", "collection_revision": manifest["revision"],
            "registration_url": manifest["registration_url"],
            "protocol_sha256": manifest["protocol_sha256"],
            "technical_evidence_sha256": manifest["technical_evidence"]["archive_sha256"],
            "collection_finished_utc": end["at_utc"], "frozen_at_utc": collection._now(),
        })
        cls.archive, cls.sidecar = cls._seal("valid")

    @classmethod
    def _seal(cls, case, *, payload=None, inventory=None, extra=()):
        archive = cls.root / f"{case}.zip"
        sidecar = cls.root / f"{case}.sha256"
        payload = cls.payload if payload is None else payload
        if inventory is None:
            inventory = {name: _sha(data) for name, data in payload.items()}
        with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=1) as bundle:
            for name, data in (*payload.items(), *extra):
                bundle.writestr(name, data)
            bundle.writestr(cli.AUDIT, cls.audit)
            bundle.writestr(cli.INVENTORY, _sums(inventory))
        with archive.open("rb") as stream:
            sidecar.write_bytes(_sums({archive.name: hashlib.file_digest(stream, "sha256").hexdigest()}))
        return archive, sidecar

    def _run_cli(self, archive, sidecar, output):
        return cli.main(["--archive", str(archive), "--sidecar", str(sidecar), "--output", str(output)])

    def test_completed_and_reserve_exhausted_tasks_use_only_retained_runs(self):
        output = self.root / "report.json"
        self.assertEqual(self._run_cli(self.archive, self.sidecar, output), 0)
        report = json.loads(output.read_text())
        self.assertEqual(report["protocol"], cli.PROTOCOL)
        self.assertEqual(report["collection"]["status"], "incomplete")
        nas, binary = report["tasks"]["nas"], report["tasks"]["binary"]
        self.assertEqual(nas["complete_seeds"], cli.PLANNED)
        self.assertEqual(len(binary["complete_seeds"]), 19)
        self.assertEqual(binary["complete_seeds"], cli.PLANNED[6:] + cli.RESERVES)
        self.assertEqual(nas["interaction"]["test"]["raw_p"], 1.0)
        self.assertEqual(binary["interaction"]["test"]["status"], "not_run_incomplete")
        self.assertEqual(binary["interaction"]["test"]["holm_input_p"], 1.0)
        self.assertEqual(report["provenance"]["archive_sha256"], self.sidecar.read_text().split()[0])
        self.assertEqual(report["provenance"]["collection_journal_sha256"], _sha(self.payload[cli.JOURNAL]))
        analysis_hashes = report["provenance"]["analysis_source_sha256"]
        self.assertEqual(set(analysis_hashes), {
            "scripts/analyze_deepseek_selector_v4.py", "scripts/deepseek_selector_v4_stats.py",
            "scripts/deepseek_selector_v4_behavior.py",
        })
        for name, digest in analysis_hashes.items():
            self.assertEqual(digest, _sha((Path(cli.__file__).resolve().parents[1] / name).read_bytes()))
        first = str(cli.PLANNED[0])
        behavior = report["behavior"]["nas"][first]["D-U"]
        self.assertEqual(behavior["model_pipeline"]["fallback_slots"]["count"], 1)
        self.assertEqual(behavior["resources"]["http_attempts"], 202)
        self.assertIsNotNone(behavior["resources"]["modeled_cost"]["all_peak_all_priceable_usage"]["complete_usd"])
        self.assertNotIn(first, report["behavior"]["binary"])
        excluded = report["excluded_resources"]["binary"][first]
        self.assertEqual(excluded["D-M"]["resources"]["http_attempts"], 4)
        self.assertEqual(excluded["D-U"]["resources"]["http_attempts"], 200)
        self.assertGreater(excluded["D-M"]["resources"]["modeled_cost"]["all_peak_all_priceable_usage"][
            "observed_subtotal_usd"], 0)

    def test_explicit_input_and_exclusive_output(self):
        with self.assertRaises(SystemExit) as missing:
            cli.main([])
        self.assertEqual(missing.exception.code, 2)
        output = self.root / "existing.json"
        output.write_bytes(b"keep me")
        with patch.object(cli, "analyze_archive") as analyze, self.assertRaises(SystemExit) as existing:
            self._run_cli(self.archive, self.sidecar, output)
        self.assertEqual(existing.exception.code, 2)
        analyze.assert_not_called()
        self.assertEqual(output.read_bytes(), b"keep me")

    def test_wrong_sidecar_hash_fails_before_zip_loading(self):
        sidecar = self.root / "wrong-digest.sha256"
        sidecar.write_bytes(_sums({self.archive.name: "0" * 64}))
        with patch.object(cli, "ZipFile") as load_zip, self.assertRaisesRegex(ValueError, "sidecar"):
            cli.analyze_archive(self.archive, sidecar)
        load_zip.assert_not_called()

    def test_inner_inventory_and_zip_members_are_checked(self):
        inventory = {name: _sha(data) for name, data in self.payload.items()}
        inventory[cli.FREEZER_FILE] = "0" * 64
        with self.assertRaisesRegex(ValueError, "member SHA-256 mismatch"):
            cli.analyze_archive(*self._seal("wrong-member", inventory=inventory))
        with self.assertRaisesRegex(ValueError, "unsafe"):
            cli.analyze_archive(*self._seal("unsafe", payload={}, extra=(("batch/../other", b"x"),)))

    def test_summary_membership_must_match_journal(self):
        payload = dict(self.payload)
        result = json.loads(payload[cli.RESULT])
        result["tasks"]["binary"]["sets"][0]["arms"]["D-U"]["pairing"] = "retained"
        payload[cli.RESULT] = payload[cli.SUMMARY] = _json(result)
        with self.assertRaisesRegex(ValueError, "summary disagrees with journal"):
            cli.analyze_archive(*self._seal("arm-disagreement", payload=payload))

    def test_paused_or_unsealed_collection_fails_closed(self):
        payload = dict(self.payload)
        result = json.loads(payload[cli.RESULT])
        result["status"] = "paused"
        payload[cli.RESULT] = payload[cli.SUMMARY] = _json(result)
        with self.assertRaisesRegex(ValueError, "paused"):
            cli.analyze_archive(*self._seal("paused", payload=payload))
        payload = dict(self.payload)
        payload[cli.JOURNAL] = b"\n".join(payload[cli.JOURNAL].splitlines()[:-1]) + b"\n"
        with self.assertRaisesRegex(ValueError, "terminal journal seal"):
            cli.analyze_archive(*self._seal("no-terminal-journal", payload=payload))

    def test_stub_manifest_and_stub_attempt_are_denied(self):
        payload = dict(self.payload)
        manifest = json.loads(payload[cli.MANIFEST])
        manifest["mode"], manifest["stub_scenario"] = "stub", "baseline"
        payload[cli.MANIFEST] = _json(manifest)
        with self.assertRaisesRegex(ValueError, "non-stub"):
            cli.analyze_archive(*self._seal("stub-manifest", payload=payload))

        payload = dict(self.payload)
        last_arm = f"{cli.COLLECTION}binary/{cli.RESERVES[-1]}/D-M.jsonl"
        records = [json.loads(line) for line in payload[last_arm].splitlines()]
        next(row for row in records if row["event"] == "attempt")["transport"] = "stub"
        payload[last_arm] = b"".join(map(_json, records))
        archive, sidecar = self._seal("stub-attempt", payload=payload)
        output = self.root / "never-created.json"
        with patch.object(stats, "reconstruct_run") as reconstruct, self.assertRaises(SystemExit) as failure:
            self._run_cli(archive, sidecar, output)
        self.assertEqual(failure.exception.code, 2)
        reconstruct.assert_not_called()
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
