"""CPU-only resume challenge: all requests, states, terminal events and outcomes are manufactured."""

import io
import json
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

from reproduction.resume_trial_guard import Bundle, Receipt, Submission, ownership, reconcile

NAMES = tuple(f"task {t}" for t in range(10))
STATES = {(t, i): sha256(f"init/{t}/{i}".encode()).hexdigest() for t in range(10) for i in range(50)}


def config(tasks, offset, trials):
    return dict(model_family="openvla", pretrained_checkpoint="synthetic/adapter", base_model_path="synthetic/base",
                task_suite_name="libero_spatial", task_ids=list(tasks), initial_state_offset=offset,
                num_trials_per_task=trials, num_steps_wait=10, seed=7, center_crop=True,
                load_in_4bit=True, load_in_8bit=False, bnb_double_quant=True, prepare_for_kbit_inference=False,
                trace_actions=True, fail_fast=True, unnorm_key="libero_spatial_no_noops")


def render(cfg, rows):
    n, start = cfg["num_trials_per_task"], cfg["initial_state_offset"]
    lines = ["Evaluation config: " + json.dumps(cfg, sort_keys=True),
             f"Selected task IDs: {cfg['task_ids']}; trials per task: {n}",
             f"Initial state indices per task: [{start}, {start + n})",
             "prepare_for_kbit_inference: False", "Task suite: libero_spatial"]
    total = hits = 0
    for row in rows:
        local = total % n + 1
        if local == 1:
            task_hits = 0
        total += 1
        task_hits += row["success"]
        hits += row["success"]
        lines += [f"Task: {row['instruction']}", f"Starting episode {local}...",
                  f"Saved rollout MP4 at path synthetic/{total}.mp4", f"Success: {row['success']}",
                  f"# episodes completed so far: {total}", f"# successes: {hits} ({hits / total * 100:.1f}%)"]
        if local == n:
            lines += [f"Current task success rate: {task_hits / n}", f"Current total success rate: {hits / total}"]
    return "\n".join(lines) + "\n"


def legacy_result(mutation):
    """Run the actual fixed-shape merger with an entirely in-memory filesystem and fake Git/task map."""
    with patch.object(sys, "path", sys.path.copy()):
        from reproduction import merge_libero_eval_runs as legacy

    source = {}
    for name, cfg, count in (("old-log", config(range(10), 0, 50), 382),
                             ("new-log", config((7, 8, 9), 0, 50), 125),
                             ("continuation-log", config((9,), 25, 25), 25)):
        rows = [{"instruction": NAMES[cfg["task_ids"][i // cfg["num_trials_per_task"]]],
                 "success": name == "old-log" and i < 5} for i in range(count)]
        source[name] = render(cfg, rows)
    if mutation == "pending":
        source["new-log"] += "Task: task 9\nStarting episode 26...\n"
    if mutation == "range":
        source["new-log"] = source["new-log"].replace("[0, 50)", "[1, 51)")

    def read(path):
        text = source[str(path)]
        return text, {"path": str(path), "sha256": sha256(text.encode()).hexdigest(), "bytes": len(text)}

    stream = io.StringIO()
    stream.close = Mock()
    argv = ["merge"]
    for option in (*source, "old-audit", "task-map-file", "libero-root", "provenance", "output"):
        argv.extend(("--" + option, option))
    audit = json.dumps({"source_sha256": read("old-log")[1]["sha256"]})
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", argv))
        stack.enter_context(patch.object(legacy, "read_text_and_hash", read))
        stack.enter_context(patch.object(Path, "read_text", lambda p: audit if str(p) == "old-audit" else "{}"))
        stack.enter_context(patch.object(Path, "read_bytes", return_value=b"synthetic"))
        stack.enter_context(patch.object(Path, "open", return_value=stream))
        stack.enter_context(patch.object(legacy.runpy, "run_path",
                                         return_value={"libero_task_map": {"libero_spatial": NAMES}}))
        stack.enter_context(patch.object(legacy.subprocess, "check_output", return_value="synthetic"))
        with redirect_stdout(io.StringIO()):
            legacy.main()
    report = json.loads(stream.getvalue())
    return report["status"], report["metric"]["score_episodes"]


def make_jobs(seed, cut, change=None):
    jobs = [Submission("prior", config(range(10), 0, 50), 382, 7),
            Submission("prefix", config((7, 8, 9), 0, 50), 100 + cut),
            Submission("tail", config((9,), cut, 50 - cut), 50 - cut)]
    packets = []
    for job in jobs:
        cfg, rows = job.config, []
        for task in cfg["task_ids"]:
            for state in range(cfg["initial_state_offset"], 50):
                if len(rows) == job.acknowledged:
                    break
                value = bit(seed, job.job, task, state)
                if (change == "excluded" and (job.job, task) == ("prior", 7)
                        or change == "retained" and (job.job, state) == ("tail", cut)):
                    value = not value
                rows.append(dict(task_id=task, instruction=NAMES[task], trial=state, success=value, error=None,
                                 init_state_sha256=STATES[task, state], checkpoint=cfg["pretrained_checkpoint"],
                                 seed=7, center_crop=True, double_quant=True,
                                 prepare_for_kbit_inference=False, bf16_autocast=False))
        packets.append(Bundle(job.job, render(cfg, rows), tuple(rows)))
    return jobs, packets


def bit(seed, job, task, state):
    return bool(sha256(f"{seed}:{job}:{task}:{state}".encode()).digest()[0] & 1)


def oracle(seed, cut, changed=False):
    # Independent ownership enumeration over the scoring grid; no reader/fixture inputs.
    wins = [0] * 10
    for t in range(10):
        for i in range(50):
            owner = "prior" if t < 7 else ("tail" if t == 9 and i >= cut else "prefix")
            wins[t] += bit(seed, owner, t, i) ^ (changed and (t, i) == (9, cut))
    return {"acknowledged": 532, "superseded": 32, "scored": 500,
            "successes": sum(wins), "per_task_successes": wins, "success_rate": sum(wins) / 500}


def receipts(packets):
    return [Receipt(p.job, 0 if p.job == "tail" else 143, p.job != "tail", p.digest()) for p in packets]


def faults(packets, cut):
    original = receipts(packets)
    yield "missing", original[:-1], packets, "missing or extra"
    yield "duplicate", original + [original[0]], packets, "duplicate Receipt"
    yield "failed_final", original[:-1] + [replace(original[-1], exit_code=1)], packets, "termination"
    yield "unauthorized_stop", [replace(original[0], authorized_stop=False)] + original[1:], packets, "termination"
    yield "stale", [replace(original[0], payload_sha256="0" * 64)] + original[1:], packets, "unbound"
    prior, prefix, tail = packets
    rows = prefix.traces
    corrupt = {
        "pending": (1, replace(prefix, text=prefix.text + f"Task: task 9\nStarting episode {cut+1}...\n"), "unfinished"),
        "range": (1, replace(prefix, text=prefix.text.replace("[0, 50)", "[1, 51)")), "header/config"),
        "orphan": (1, replace(prefix, traces=rows + tail.traces[:1]), "orphaned"),
        "state": (1, replace(prefix, traces=({**rows[0], "init_state_sha256": "f" * 64},) + rows[1:]), "wrong terminal"),
        "duplicate_trial": (1, replace(prefix, traces=rows[:1] * 2 + rows[2:]), "wrong terminal"),
        "disagreement": (1, replace(prefix, traces=({**rows[0], "success": not rows[0]["success"]},) + rows[1:]),
                         "log/trace"),
        "superseded_error": (0, replace(prior, traces=prior.traces[:-1] + ({**prior.traces[-1], "error": "failed"},)),
                             "invalid terminal"),
    }
    for label, (index, replacement, reason) in corrupt.items():
        modified = packets.copy()
        modified[index] = replacement
        yield label, receipts(modified), modified, reason


def benchmark(seed, cuts=range(1, 50)):
    if len(seed) != 32 or bytes.fromhex(seed).hex() != seed:
        raise ValueError("provide a 128-bit lowercase hexadecimal seed")
    answers, rejected, controls = [], {}, 0
    for cut in cuts:
        jobs, packets = make_jobs(seed, cut)
        outcome = reconcile(jobs, receipts(packets), packets, NAMES, STATES)
        if outcome != oracle(seed, cut):
            raise ValueError(f"oracle mismatch: cut {cut}")
        answers.append(outcome)
        if cut not in (1, 25, 49):
            continue
        for change in ("excluded", "retained"):
            _, modified = make_jobs(seed, cut, change)
            observed = reconcile(jobs, receipts(modified), modified, NAMES, STATES)
            if observed != oracle(seed, cut, changed=change == "retained"):
                raise ValueError(f"incorrect scoring after {change} change: cut {cut}")
            controls += 1
        for label, terminal, modified, reason in faults(packets, cut):
            try:
                reconcile(jobs, terminal, modified, NAMES, STATES)
            except ValueError as exc:
                if reason not in str(exc):
                    raise
                rejected[label] = rejected.get(label, 0) + 1
            else:
                raise ValueError(f"accepted {label}: cut {cut}")
    return {"scope": "manufactured jobs only; no model or simulator evaluation", "seed": seed,
            "seed_sha256": sha256(bytes.fromhex(seed)).hexdigest(), "nominal_exact": len(answers),
            "metamorphic_exact": controls, "rejected_by_fault": rejected,
            "answers_sha256": sha256(json.dumps(answers, sort_keys=True).encode()).hexdigest()}


class ResumeTests(unittest.TestCase):
    def test_legacy_merger_witnesses(self):
        expected = ("verified_complete_segmented_assembly", 500)
        self.assertEqual(legacy_result("nominal"), expected)
        for variant in ("pending", "range"):
            try:
                observed = legacy_result(variant)
            except ValueError:
                continue  # A future repair may reject the baseline's invalid inputs.
            if observed == expected:
                legacy = Path(__file__).with_name("merge_libero_eval_runs.py")
                self.assertEqual(sha256(legacy.read_bytes()).hexdigest(),
                                 "12d9ece57eef6600d891b06d5a1dd600b094c7f57f3faa7ff15a144688bfc3dd",
                                 "new merger still accepted an invalid segment")

    def test_development_controls(self):
        report = benchmark("0" * 32, (1, 25, 49))
        self.assertEqual((report["nominal_exact"], report["metamorphic_exact"]), (3, 6))
        self.assertEqual(len(report["rejected_by_fault"]), 12)
        self.assertEqual(set(report["rejected_by_fault"].values()), {3})

    def test_no_outcomes_needed_to_reject_overlap_or_policy_drift(self):
        jobs, _ = make_jobs("0" * 32, 25)
        for change in ({"initial_state_offset": 24}, {"seed": 8}, {"bnb_double_quant": False}):
            bad = replace(jobs[-1], config={**jobs[-1].config, **change})
            with self.assertRaisesRegex(ValueError, "drift, gap or overlap"):
                ownership(jobs[:-1] + [bad])
        with self.assertRaises(ValueError):
            ownership([replace(jobs[0], superseded_task=5)] + jobs[1:])

    def test_canceling_success_swaps_preserve_counts_but_not_terminal_identity(self):
        jobs, packets = make_jobs("0" * 32, 25)
        traces = [dict(row) for row in packets[-1].traces]
        for label in (True, False):
            row = next(r for r in traces if r["success"] is label and not r.get("changed"))
            row.update(success=not label, changed=True)
        self.assertEqual(sum(r["success"] for r in traces), sum(r["success"] for r in packets[-1].traces))
        packets[-1] = replace(packets[-1], traces=tuple(traces))
        with self.assertRaisesRegex(ValueError, "log/trace"):
            reconcile(jobs, receipts(packets), packets, NAMES, STATES)

    def test_real_evaluator_text_and_terminal_format(self):
        from reproduction import test_libero_action_contract as loop

        loop.LoopTests.setUp(self)
        self.cfg.trace_actions = self.cfg.fail_fast = True
        self.cfg.num_trials_per_task = 50
        self.cfg.expected_action_contract_sha256 = None
        g = self.evaluate.__globals__
        suite = g["benchmark"].get_benchmark_dict()[loop.SUITE]()
        suite.n_tasks = 10
        suite.get_task_init_states = lambda task: [[task, i] for i in range(50)]
        g["get_libero_env"] = lambda task, *a, **kw: (self.env, NAMES[task])
        g["save_rollout_video"] = lambda *a, log_file, **kw: log_file.write("Saved rollout MP4 at path synthetic\n")
        rows = []

        class Trace(io.StringIO):
            def __exit__(self, *args):
                rows.append(json.loads(self.getvalue()))
                return super().__exit__(*args)

        with patch.object(Path, "open", lambda path, mode: Trace()):
            loop.LoopTests.run_loop(self)
        cfg = vars(self.cfg).copy()
        cfg.pop("expected_action_contract_sha256")
        cfg.pop("capture_action_tokens")
        job = Submission("all", cfg, 500)
        packet = Bundle("all", self.log.getvalue(), tuple(rows))
        terminal = Receipt("all", 0, False, packet.digest())
        states = {k: sha256(loop.Array(k).tobytes()).hexdigest() for k in STATES}
        result = reconcile([job], [terminal], [packet], NAMES, states)
        self.assertEqual((result["acknowledged"], result["successes"]), (500, 500))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", help="new manufactured challenge; omit to verify the published result")
    args = parser.parse_args()
    if args.seed is not None:
        print(json.dumps(benchmark(args.seed), sort_keys=True, indent=2))
    else:
        expected = json.loads((Path(__file__).parent / "results/resume_challenge_v1.json").read_bytes())
        if benchmark(expected["seed"]) != expected:
            raise SystemExit("resume challenge replay mismatch")
        print("Manufactured resume challenge verified; no model or simulator run.")
