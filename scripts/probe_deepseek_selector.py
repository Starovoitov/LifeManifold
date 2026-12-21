#!/usr/bin/env python3
"""Probe DeepSeek with fixed NAS/Binary parents; never run MAP-Elites."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib import error, request

ENDPOINT = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-v4-pro"
EXPECTED_RELEASE = "deepseek-v4-pro-0813"
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
NAS_OPS = ("none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3")
TASKS = {
    "nas": ("nas201", {"ops": ["skip_connect", "nor_conv_1x1", "none",
                              "avg_pool_3x3", "nor_conv_3x3", "skip_connect"]}),
    "binary": ("pcg_binary", {"rows": ["1" * 14 if row == 6 else "0" * 14
                                      for row in range(14)]}),
}


def build_payload(task):
    prefix, parent = TASKS[task]
    system = (PROMPTS / f"{prefix}_llm_emitter_system.txt").read_text(encoding="utf-8")
    user = (PROMPTS / f"{prefix}_llm_emitter_user.txt").read_text(encoding="utf-8")
    return {
        "model": MODEL,
        "thinking": {"type": "disabled"},
        "temperature": 0.2,
        "max_tokens": 350,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user.format(
                parent_json=json.dumps(parent, separators=(",", ":"), sort_keys=True)
            )},
        ],
    }


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _token_count(obj, key):
    value = obj.get(key)
    return value if type(value) is int and value >= 0 else None


def _object(value):
    return value if isinstance(value, dict) else {}


def schema_valid(task, content):
    if not isinstance(content, str):
        return False
    try:
        candidate = json.loads(content, object_pairs_hook=_unique_object)
    except ValueError:
        return False
    if not isinstance(candidate, dict):
        return False
    if task == "nas":
        ops = candidate.get("ops")
        return (set(candidate) == {"ops"} and isinstance(ops, list)
                and len(ops) == 6 and all(op in NAS_OPS for op in ops))
    rows = candidate.get("rows")
    return (set(candidate) == {"rows"} and isinstance(rows, list) and len(rows) == 14
            and all(isinstance(row, str) and len(row) == 14 and set(row) <= {"0", "1"}
                    for row in rows))


def summarize(task, response):
    response = _object(response)
    choices = response.get("choices")
    choice = _object(choices[0]) if isinstance(choices, list) and choices else {}
    message = _object(choice.get("message"))
    usage = _object(response.get("usage"))
    tokens = _token_count(_object(usage.get("completion_tokens_details")), "reasoning_tokens")
    reason = choice.get("finish_reason")
    model = response.get("model")
    model_id = model.casefold() if isinstance(model, str) else None
    model_check = {MODEL: "alias_only", EXPECTED_RELEASE: "expected_release"}.get(
        model_id, "missing_or_unexpected_model"
    )
    reasoning = message.get("reasoning_content")
    return {
        "task": task,
        "model_check": model_check,
        "fingerprint_present": bool(response.get("system_fingerprint")),
        "finish_reason": reason if reason in ("stop", "length", "content_filter", "tool_calls")
        else None,
        "reasoning_content_present": bool(reasoning),
        "reasoning_tokens": tokens,
        "prompt_tokens": _token_count(usage, "prompt_tokens"),
        "completion_tokens": _token_count(usage, "completion_tokens"),
        "prompt_cache_hit_tokens": _token_count(usage, "prompt_cache_hit_tokens"),
        "prompt_cache_miss_tokens": _token_count(usage, "prompt_cache_miss_tokens"),
        "schema_valid": (reason == "stop" and not message.get("refusal")
                         and schema_valid(task, message.get("content"))),
    }


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(*TASKS, "both"), default="both")
    parser.add_argument("--live", action="store_true",
                        help="Send one paid request per selected task; default is offline.")
    args = parser.parse_args(argv)
    tasks = tuple(TASKS) if args.task == "both" else (args.task,)
    payloads = {task: build_payload(task) for task in tasks}
    if not args.live:
        print(json.dumps({"mode": "offline", "requests": payloads}, indent=2))
        return 0
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        parser.exit(2, "DEEPSEEK_API_KEY is not set; no request sent.\n")

    opener = request.build_opener(_NoRedirect())
    valid = True
    for task, payload in payloads.items():
        req = request.Request(ENDPOINT, data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json",
                                       "Authorization": f"Bearer {key}"})
        started = time.monotonic()
        try:
            with opener.open(req, timeout=20) as reply:
                body = json.load(reply)
        except error.HTTPError as exc:
            print(f"{task}: DeepSeek HTTP {exc.code}; no further requests.", file=sys.stderr)
            return 1
        except (OSError, ValueError):
            print(f"{task}: transport or response envelope error; no further requests.",
                  file=sys.stderr)
            return 1
        result = summarize(task, body)
        result["elapsed_ms"] = round((time.monotonic() - started) * 1000)
        print(json.dumps(result), flush=True)
        if (result["model_check"] == "missing_or_unexpected_model"
                or result["reasoning_content_present"] or (result["reasoning_tokens"] or 0) > 0):
            print("Model or non-thinking mode check failed; no further requests.", file=sys.stderr)
            return 1
        valid = valid and result["schema_valid"]
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
