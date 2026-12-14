"""Replay the pinned CPU release using only the Python standard library. Never launch a model or write a run."""

import argparse
import io
import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "80dc4619e2efc0ba396cb2fd36f1573e50cd8b16e249c5b566aafb2f8afd7d6c"
PHASES = (
    ("Archive accounting and paired diagnostics", 24, ("replay_libero_evidence", "libero_eval_results")),
    ("Task 6 labels, sampling and query gates", 51,
     ("task6_token_controls", "task6_matched_frames", "task6_action_controls", "task6_sampling",
      "task6_sampling_transfer", "task6_certificates")),
    ("Action contracts and CPU capture stand-ins", 40,
     ("libero_action_contract", "action_token_witnesses", "action_token_exclusions", "action_token_capture")),
    ("Manufactured resume controls", 5, ("resume_trial_guard",)),
)


def checked(name, expected):
    path = ROOT / name
    if not path.is_file() or path.resolve() != path or not path.is_relative_to(ROOT):
        raise ValueError(f"missing or indirect release input: {name}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"release digest mismatch: {name}")
    return raw


def run_phase(label, count, modules):
    suite = unittest.TestLoader().loadTestsFromNames(["reproduction.test_" + name for name in modules])
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0, failfast=True).run(suite)
    if not result.wasSuccessful() or result.testsRun != count or result.skipped or result.expectedFailures:
        raise ValueError(f"{label}: expected {count} passing checks\n{stream.getvalue()}")
    print(f"PASS  {label}: {count} tests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-logs", type=Path, metavar="DIR",
                        help="additionally require both original official logs; missing or changed input fails")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error("Python 3.10+ required")
    sys.dont_write_bytecode = True
    release = json.loads(checked("reproduction/cpu_release_v1.json", MANIFEST))
    for name, digest in release["files"].items():
        checked(name, digest)
    print(f"PASS  {len(release['files'])} pinned inputs from {release['source_commit'][:12]}")
    if args.official_logs is None:
        print("NOT CHECKED  Original official logs (use --official-logs DIR to require them).")
    else:
        from reproduction.replay_libero_evidence import verify_official_logs

        verify_official_logs(args.official_logs)
        print("PASS  Original official logs: 500 control and 10 paired trials.")
    print("NOT CHECKED  Original segmented adapter logs; only archived audits and provenance are replayed.")
    for phase in PHASES:
        run_phase(*phase)

    from reproduction.test_resume_trial_guard import benchmark

    def snapshot(name):
        file = f"reproduction/results/{name}_v1.json"
        return json.loads(checked(file, release["files"][file]))

    challenge = snapshot("resume_challenge")
    digest = sha256(bytes.fromhex(challenge["seed"])).hexdigest()
    if digest != release["resume_seed_sha256"] or digest != challenge["seed_sha256"]:
        raise ValueError("revealed seed differs from the pre-score commitment")
    if benchmark(challenge["seed"]) != challenge:
        raise ValueError("manufactured resume replay differs from the committed result")
    print(f"PASS  Resume commitment {release['resume_chain']['commitment'][:12]}: "
          f"{challenge['nominal_exact']} splits, {challenge['metamorphic_exact']} label controls, "
          f"{sum(challenge['rejected_by_fault'].values())} rejected faults.")
    suites = snapshot("libero_replay")["suite_summaries"]
    for label, key in (("Official checkpoint", "official_dq_off"), ("Local adapter", "adapter_dq_on")):
        arm = suites[key]
        print(f"ARCHIVE  {label}: {arm['successes']}/{arm['scored']}")
    visits = snapshot("task6_single_visit")
    print(f"ARCHIVE  Task 6 single-visit query gate: {visits['primary_queries']}/{visits['dense_queries']}; "
          f"passed={visits['primary_pass']}. No speed measurement.")
    print("CPU replay complete. No new policy predictions, simulator outcomes or training.")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        raise SystemExit(f"CPU replay stopped: {error}") from error
