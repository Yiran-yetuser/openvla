"""Read the historical W&B file locally, exporting only an allow-list of training measurements."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .score import RESULTS

SOURCE = "ed02be8d5c5850feb70b1e8c57523e9fe7d14cb4994e8d1388f78e8dfd06cbab"
COMMIT = "a6e4994b16eecf1b1fc4ac8ba98cf05b04429530"
METRICS = ("train_loss", "action_accuracy", "l1_loss")
FLAGS = (
    "dataset_name",
    "batch_size",
    "grad_accumulation_steps",
    "max_steps",
    "save_steps",
    "learning_rate",
    "use_lora",
    "use_quantization",
    "image_aug",
    "shuffle_buffer_size",
    "lora_rank",
    "lora_dropout",
)


def extract(path):
    """Import the W&B protobuf reader only for extraction. Do not initialize or sync a run."""
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("expected the original local training log")
    rows, configs, exits = [], [], []
    saves = Counter()
    store = DataStore()
    store.open_for_scan(str(path))
    try:
        while True:
            raw = store.scan_data()
            if raw is None:
                break
            msg = Record.FromString(raw)
            kind = msg.WhichOneof("record_type")
            if kind == "history":
                values = {}
                for item in msg.history.item:
                    key = item.nested_key[-1] if item.nested_key else item.key
                    if key in ("_step", *METRICS):
                        values[key] = json.loads(item.value_json)
                rows.append([values[k] for k in ("_step", *METRICS)])
            elif kind == "environment" and msg.environment.args:
                args = list(msg.environment.args)
                flags = {f[2:]: args[i + 1] for i, f in enumerate(args) if f.startswith("--") and f[2:] in FLAGS}
                configs.append(dict(flags=flags, commit=msg.environment.git.commit))
            elif kind == "output_raw":
                saves.update(re.findall(r"Saving Model Checkpoint for Step (\d+)", msg.output_raw.line))
            elif kind == "exit":
                exits.append(msg.exit.exit_code)
    finally:
        store.close()
    if len(configs) != 1 or configs[0]["commit"] != COMMIT or exits != [0]:
        raise ValueError("unexpected source, arguments or termination")
    return dict(
        source_sha256=SOURCE,
        **configs[0],
        exit_code=exits[0],
        save_messages=dict(saves),
        columns=["step", *METRICS],
        readings=rows,
    )


def save_schedule(updates, accumulation, interval):
    """Reconstruct the old batch index tests. No assertion that every write persisted."""
    if min(updates, accumulation, interval) < 1:
        raise ValueError("positive step counts required")
    # That revision used (batch_idx+1)%accumulation for updates, but the
    # floor-divided, zero-based index for *both* checkpoint and stop conditions.
    batches = 0
    saves = Counter()
    for batch in range(updates * accumulation + 1):
        if (batch + 1) % accumulation == 0:
            batches += 1
        idx = batch // accumulation
        if idx > 0 and idx % interval == 0:
            saves[str(idx)] += 1
        if idx == updates:
            break
    return dict(optimizer_steps=batches, backward_passes=batch + 1, save_messages=dict(saves))


def summarize(data):
    if data["source_sha256"] != SOURCE or data["commit"] != COMMIT or data["exit_code"] != 0:
        raise ValueError("unexpected training provenance")
    rows, cfg = data["readings"], data["flags"]
    n, b, a, i = (int(cfg[k]) for k in ("max_steps", "batch_size", "grad_accumulation_steps", "save_steps"))
    if (n, b, a, i) != (3500, 2, 8, 500) or data["columns"] != ["step", *METRICS]:
        raise ValueError("unexpected training configuration")
    if [r[0] for r in rows] != list(range(0, n + 1, 10)):
        raise ValueError("missing, repeated or unordered W&B steps")
    schedule = save_schedule(n, a, i)
    if schedule["save_messages"] != data["save_messages"]:
        raise ValueError("checkpoint messages disagree with source loop")
    for row in rows:
        if len(row) != 4 or not all(math.isfinite(v) and v >= 0 for v in row) or row[2] > 1 or row[3] > 2:
            raise ValueError("invalid training metric")
    blocks = []
    for end in range(i, n + 1, i):
        part = [r for r in rows if end - i < r[0] <= end]
        # Mean of the saved monitoring points, not every example in an interval.
        block = dict(above=end - i, through=end, count=len(part))
        for col, key in enumerate(METRICS, 1):
            block[key] = round(float(sum(Fraction(r[col]) for r in part) / len(part)), 8)
        blocks.append(block)
    return dict(
        log_points=len(rows),
        effective_batch=b * a,
        optimizer_sample_slots=schedule["optimizer_steps"] * b * a,
        backward_passes=schedule["backward_passes"],
        save_messages=sum(data["save_messages"].values()),
        last_point=dict(zip(METRICS, rows[-1][1:])),
        windows=blocks,
    )


def verify(path=RESULTS / "training.json"):
    data = json.loads(path.read_text())
    summary = summarize(data)
    if summary != data["summary"]:
        raise ValueError("training curve summary differs")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path, help="path to the original offline .wandb file")
    p.add_argument("--out", type=Path, default=RESULTS / "training.json")
    args = p.parse_args()
    if args.extract:
        data = extract(args.extract)
        data["summary"] = summarize(data)
        with args.out.open("x") as f:
            json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(verify(args.out), indent=2, allow_nan=False))
