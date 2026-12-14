"""Fail-closed LIBERO-Spatial terminal reconciliation for new, fully instrumented runs.

All inputs are in memory. Supply the outcome-blind plan and state table independently
of the complete set of terminal trace projections, process logs and trusted receipts.
This does not establish process identity or authenticate the receipt authority.
"""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Optional

from reproduction.libero_eval_results import parse_eval_text
from reproduction.motion_evidence import require

GRID = {(t, i) for t in range(10) for i in range(50)}


@dataclass(frozen=True)
class Submission:
    job: str
    config: dict
    acknowledged: int  # predeclared prefix length, not a count inferred from successes
    superseded_task: Optional[int] = None  # only the entire last partial task may be replaced


@dataclass(frozen=True)
class Bundle:
    job: str
    text: str
    traces: tuple  # complete ordered terminal projections; include superseded and orphaned rows

    def digest(self):
        raw = json.dumps((self.job, self.text, self.traces), sort_keys=True, allow_nan=False, separators=(",", ":"))
        return sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class Receipt:
    job: str
    exit_code: int
    authorized_stop: bool
    payload_sha256: str


def indexed(items, record_type):
    result = {}
    for row in items:
        require(isinstance(row, record_type) and type(row.job) is str and row.job and row.job not in result,
                f"invalid or duplicate {record_type.__name__}")
        result[row.job] = row
    return result


def ownership(submissions):
    """No log, terminal trace, process result or outcome argument is accepted here."""
    jobs = indexed(submissions, Submission)
    keys, chosen, common = {}, [], set()
    for name, job in jobs.items():
        c = job.config
        require(c["task_suite_name"] == "libero_spatial" and c["model_family"] == "openvla"
                and c["trace_actions"] is True and c["fail_fast"] is True
                and type(c["num_steps_wait"]) is int and c["num_steps_wait"] >= 0
                and not (c["load_in_4bit"] and c["load_in_8bit"])
                and type(c["seed"]) is int and type(c["pretrained_checkpoint"]) is str and c["pretrained_checkpoint"]
                and all(type(c[k]) is bool for k in ("center_crop", "prepare_for_kbit_inference", "bnb_double_quant",
                                                     "load_in_4bit", "load_in_8bit")), "unsupported submission")
        variable = {"task_ids", "num_trials_per_task", "initial_state_offset", "run_id_note", "local_log_dir"}
        common.add(json.dumps({k: v for k, v in c.items() if k not in variable}, sort_keys=True, allow_nan=False))
        tasks = list(range(10)) if c["task_ids"] is None else c["task_ids"]
        start, n, committed = c["initial_state_offset"], c["num_trials_per_task"], job.acknowledged
        require(type(tasks) is list and tasks and all(type(t) is int and 0 <= t < 10 for t in tasks)
                and len(set(tasks)) == len(tasks) and all(type(x) is int for x in (start, n, committed))
                and 0 <= start < start + n <= 50 and 0 < committed <= n * len(tasks), "invalid job range")
        keys[name] = [(tasks[i // n], start + i % n) for i in range(committed)]
        drop = job.superseded_task
        require(drop is None or (type(drop) is int and committed % n and keys[name][-1][0] == drop),
                "only a partial final task may be superseded")
        chosen.extend(k for k in keys[name] if k[0] != drop)
    require(len(common) == 1 and len(chosen) == 500 and set(chosen) == GRID, "policy drift, gap or overlap")
    return jobs, keys


def check_log(job, bundle, names, keys, short):
    c, rows = job.config, bundle.traces
    tasks = list(range(10)) if c["task_ids"] is None else c["task_ids"]
    n, start = c["num_trials_per_task"], c["initial_state_offset"]
    lines = [line.strip() for line in bundle.text.splitlines() if line.strip()]
    headers = ["Evaluation config: " + json.dumps(c, sort_keys=True, allow_nan=False),
               f"Selected task IDs: {tasks}; trials per task: {n}",
               f"Initial state indices per task: [{start}, {start + n})",
               f"prepare_for_kbit_inference: {c['prepare_for_kbit_inference']}", "Task suite: libero_spatial"]
    require(lines[:5] == headers, "header/config differs from submission")
    report = parse_eval_text(bundle.text, expected_tasks=len(tasks), trials_per_task=n)
    require(not report["runtime_errors"] and report["pending_trial"] is None and not report["pending_total_summary"]
            and report["episodes"] == len(keys) and report["completed_task_summaries"] == len(keys) // n
            and report["status"] == ("incomplete" if short else "complete"), "unfinished or invalid log")
    # The arithmetic reader tolerates unrelated lines. Require the runner's exact event order as well.
    require(len(lines) == 5 + 6 * len(keys) + 2 * (len(keys) // n), "unexpected or missing log event")
    for i, (task, _) in enumerate(keys):
        pos = 5 + 6 * i + 2 * (i // n)
        require(lines[pos] == f"Task: {names[task]}" and lines[pos + 1] == f"Starting episode {1 + i % n}..."
                and lines[pos + 2].startswith("Saved rollout MP4 at path ")
                and lines[pos + 3] == f"Success: {rows[i]['success']}", "log/trace trial mismatch")


def reconcile(submissions, receipts, bundles, names, state_sha256):
    """Return a score only after checking all planned coverage, process terminals and trace identities."""
    jobs, keys = ownership(submissions)
    require(len(names) == len(set(names)) == 10 and all(type(s) is str and s.strip() == s and s for s in names)
            and state_sha256.keys() == GRID
            and all(re.fullmatch("[0-9a-f]{64}", d) for d in state_sha256.values()), "bad reference identities")
    terminals, payloads = indexed(receipts, Receipt), indexed(bundles, Bundle)
    require(jobs.keys() == terminals.keys() == payloads.keys(), "missing or extra terminal/bundle")
    wins = [0] * 10
    for name, job in jobs.items():
        c, receipt, bundle = job.config, terminals[name], payloads[name]
        task_count = 10 if c["task_ids"] is None else len(c["task_ids"])
        short = job.acknowledged < task_count * c["num_trials_per_task"]
        require(type(receipt.exit_code) is int and receipt.exit_code == (143 if short else 0)
                and receipt.authorized_stop is short, "unexpected job termination")
        require(receipt.payload_sha256 == bundle.digest(), "stale or unbound receipt")
        require(len(bundle.traces) == job.acknowledged, "missing or orphaned terminal trace")
        for row, (task, state) in zip(bundle.traces, keys[name]):
            require(type(row["task_id"]) is int and type(row["trial"]) is int
                    and (row["task_id"], row["trial"]) == (task, state)
                    and row["instruction"] == names[task] and row["init_state_sha256"] == state_sha256[task, state],
                    "wrong terminal trial or state")
            require(row["checkpoint"] == c["pretrained_checkpoint"] and type(row["seed"]) is int
                    and row["seed"] == c["seed"] and row["center_crop"] is c["center_crop"]
                    and row["double_quant"] is c["bnb_double_quant"]
                    and row["prepare_for_kbit_inference"] is row["bf16_autocast"] is c["prepare_for_kbit_inference"]
                    and row["error"] is None and type(row["success"]) is bool, "invalid terminal trace")
            if task != job.superseded_task:
                wins[task] += row["success"]
        check_log(job, bundle, names, keys[name], short)
    acknowledged = sum(map(len, keys.values()))
    return {"acknowledged": acknowledged, "superseded": acknowledged - 500, "scored": 500,
            "successes": sum(wins), "per_task_successes": wins, "success_rate": sum(wins) / 500}
