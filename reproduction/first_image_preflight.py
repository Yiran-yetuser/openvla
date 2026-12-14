"""Read-only, Ubuntu-only path screen for one new full vs 3500-step first image.

From /home/yyz/openvla: python3 -I -B -S reproduction/first_image_preflight.py
1 = missing/ambiguous paths, 0 = named paths only; NEITHER admits inference.
No archive, glob, asset reads, model loading or writes. Run on a stable tree;
lstat is not an atomic snapshot. Links are unresolved, not proof of absence.

The separate task-6 step-050 inventory (13 missing at qualification) is NOT
this pair. A fixed-image processor comparison can use both authenticated
preprocessor configs with one pinned image processor, without weights, LoRA
or tokenization. That isolates image settings, not actual AutoProcessor routing.
A model query additionally needs independent content checks on complete inventories,
a qualified offline runtime and a shared authorized image and instruction.
Neither query needs training TFDS, optimizer state or simulator episodes.
"""
import json
import stat
from pathlib import Path

# Fixed selectors from download_official_control.DEST, audit_episode_split.BASE
# and fit_small_sample.SOURCE at 4dcbcf2. No fallback to another checkpoint.
ROOT = Path("/home/yyz/openvla")
FULL = ROOT / "cache/official_libero_spatial"
BASE = Path("/home/yyz/.cache/huggingface/hub/models--openvla--openvla-7b/snapshots/"
            "47a0ec7fc4ec123775a391911046cf33cf9ed83f")
LOCAL = ROOT / ("adapter-tmp/libero_spatial_full_paper/openvla-7b+libero_spatial_no_noops+"
                "b16+lr-0.0005+lora-r32+dropout-0.0+q-4bit--image_aug")
IMAGE, MARKER, STATS = "preprocessor_config.json", "adapter_config.json", "dataset_statistics.json"
# audit_episode_split.main reads shard names from the index; never guess them.
BASE_FILES = (IMAGE, "config.json", "model.safetensors.index.json", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json", "modeling_prismatic.py",
              "configuration_prismatic.py", "processing_prismatic.py")
LOCAL_FILES = (MARKER, "adapter_model.safetensors", STATS)


def kind(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unresolved"
    if stat.S_ISLNK(info.st_mode):
        return "link_not_followed"
    if stat.S_ISDIR(info.st_mode):
        return "directory"
    if stat.S_ISREG(info.st_mode):
        return "nonempty" if info.st_size else "empty"
    return "special"


def inspect(root, names):
    for part in (*reversed(root.parents), root):
        state = kind(part)
        if state != "directory":
            return {"path": str(root), "blocked_at": str(part), "state": state, "files": {}}
    return {"path": str(root), "state": "directory", "files": {name: kind(root / name) for name in names}}


def screen():
    # get_vla can use embedded config.norm_stats on full models; an external override is optional.
    records = {"official": inspect(FULL, (IMAGE, "config.json", MARKER, STATS)),
               "oxe_candidate": inspect(BASE, (*BASE_FILES, MARKER)),
               "adapter3500": inspect(LOCAL, LOCAL_FILES)}
    full = records["official"]["files"]
    base = records["oxe_candidate"]["files"]
    local = records["adapter3500"]["files"]
    configs = {"official": full.get(IMAGE) == "nonempty", "oxe_candidate": base.get(IMAGE) == "nonempty"}
    queries = {
        "official": configs["official"] and full.get("config.json") == "nonempty"
                    and full.get(MARKER) == "absent" and full.get(STATS) in ("absent", "nonempty"),
        "adapter3500": base.get(MARKER) == "absent" and all(base.get(k) == "nonempty" for k in BASE_FILES)
                       and all(local.get(k) == "nonempty" for k in LOCAL_FILES),
    }
    return {"scope": "lstat_only_not_admission", "sources": records,
            "image_config_candidates": configs, "generation_path_candidates": queries,
            "generation_candidate_count": sum(queries.values()),
            "not_checked": ["official revision 962318cec55ac10993ff0f5f43eda9a270b4c873, tokenizer and weights",
                            "OXE snapshot identity and three index-selected shards; adapter base ID and weights",
                            "trusted hashes, code, runtime, normalization, shared input and scheduling"]}


if __name__ == "__main__":
    if Path.cwd() != ROOT or Path(__file__).absolute().parents[1] != ROOT:
        raise SystemExit("Run only in the declared Ubuntu checkout")
    result = screen()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["generation_candidate_count"] == 2 else 1)
