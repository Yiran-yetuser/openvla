"""Narrow LIBERO/OpenVLA adapter. The scoring and monitor modules do not import the GPU stack."""

import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .decoder import FIRST_ID, STOP_ID, AxisDecoder, action_grid

PINS = json.loads(Path(__file__).with_name("weights.json").read_text())
SUITE = "libero_spatial"
LIBERO_REV = "8f1084e3132a39270c3a13ebe37270a43ece2a01"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_weights(root, hashes):
    for name, expected in hashes.items():
        if digest(root / name) != expected:
            raise ValueError(f"unexpected checkpoint bytes: {name}")


def configure(lab):
    """Scope LIBERO to this process. Avoid touching the user's ~/.libero configuration."""
    root = lab.resolve() / "LIBERO" / "libero" / "libero"
    cfg = dict(
        benchmark_root=root,
        bddl_files=root / "bddl_files",
        init_states=root / "init_files",
        assets=root / "assets",
        datasets=lab.resolve() / "datasets",
    )
    cfg["datasets"].mkdir(exist_ok=True)
    if not all(path.is_dir() for path in cfg.values()):
        raise FileNotFoundError(f"incomplete LIBERO checkout under {lab}")
    path = lab.resolve() / "config" / "config.yaml"
    path.parent.mkdir(exist_ok=True)
    content = json.dumps(cfg, default=str, sort_keys=True)
    if path.exists():
        if path.read_text() != content:
            raise ValueError("different local LIBERO config")
    else:
        with path.open("x") as f:
            f.write(content)
    os.environ.update(
        LIBERO_CONFIG_PATH=str(path.parent),
        MUJOCO_GL="egl",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_TF="0",
        TOKENIZERS_PARALLELISM="false",
    )
    return path


def setup(lab):
    """Call before third-party imports."""
    import subprocess

    configure(lab)
    repo = lab.resolve() / "LIBERO"
    if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() != LIBERO_REV:
        raise ValueError("wrong LIBERO revision")
    subprocess.run(["git", "-C", str(repo), "diff", "--exit-code", "--quiet", "HEAD", "--", "libero"], check=True)
    sys.path.insert(0, str(repo))

    import cv2
    import torch
    from libero.libero import benchmark

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    return benchmark.get_benchmark_dict()[SUITE]()


def initial_states(task):
    """Read the pinned, NumPy-based pruned initial states using restricted deserialization."""
    import torch
    from libero.libero import get_libero_path

    path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    # NumPy 2 renamed the defining module to numpy._core. Pin its spelling in LIBERO.
    reconstruct = (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct")
    allowed = [reconstruct, np.ndarray, np.dtype, type(np.dtype(float)), type(np.dtype("f"))]
    with torch.serialization.safe_globals(allowed):
        states = torch.load(path, weights_only=True, map_location="cpu")
    a = np.asarray(states)
    if a.ndim != 2 or len(a) < 50 or not np.isfinite(a).all():
        raise ValueError(f"invalid state file: {path}")
    return a


class World:
    def __init__(self, env, obs):
        self.env = env
        self.obs = obs

    def observe(self):
        from experiments.robot.libero.libero_utils import get_libero_image

        return get_libero_image(self.obs, 224), self.obs["robot0_eef_pos"].tolist()

    def step(self, action):
        self.obs, _, done, _ = self.env.step(list(action))
        return done


def reset(env, initial):
    from experiments.robot.libero.libero_utils import get_libero_dummy_action

    env.reset()
    world = World(env, env.set_init_state(initial.copy()))
    for _ in range(10):
        if world.step(get_libero_dummy_action("openvla")):
            raise ValueError("unexpected terminal during settling")
    return world


@contextmanager
def environment(task):
    import gc

    from experiments.robot.libero.libero_utils import get_libero_env
    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    env, _ = get_libero_env(task, "openvla", resolution=256)
    try:
        yield env
    finally:
        env.close()
        gc.collect()


@contextmanager
def simulator(task, initial):
    """Avoid inheriting the previous trial's simulator or randomization state."""
    with environment(task) as env:
        yield reset(env, initial)


def shift(pulse):
    """Three alternate positions, preserving the official 90% area crop."""
    side = math.sqrt(0.9)
    y, x = [(0.5, 0.5), (0.5, 0.0), (0.5, 1.0), (1.0, 0.5)][pulse]
    top, left = (1 - side) * y, (1 - side) * x
    return top, left, top + side, left + side


def crop(rgb, pulse):
    import tensorflow as tf

    image = tf.image.convert_image_dtype(rgb, tf.float32)
    result = tf.image.crop_and_resize(image[None], [shift(pulse)], [0], (224, 224))[0]
    return tf.image.convert_image_dtype(tf.clip_by_value(result, 0, 1), tf.uint8, saturate=True).numpy()


class TokenLog:
    """Last logits processor. Capture the actual greedy decisions, without a second sample or forward."""

    def __init__(self):
        self.ids = []

    def __call__(self, input_ids, scores):
        self.ids.append(scores[0].argmax())
        return scores


class Policy:
    """One generation per decision. Keep the upstream prompt, normalization and simulator conventions."""

    def __init__(self, root):
        verify_weights(root, PINS["sha256"])
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig

        from experiments.robot.libero.action_contract import ActionContract
        from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

        config = OpenVLAConfig.from_pretrained(root, local_files_only=True)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
        )
        self.net = OpenVLAForActionPrediction.from_pretrained(
            root,
            config=config,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            quantization_config=quant,
            low_cpu_mem_usage=True,
            local_files_only=True,
            use_safetensors=True,
        ).eval()
        self.net.norm_stats = json.loads((root / "dataset_statistics.json").read_text())
        self.stats = self.net.get_action_stats(SUITE)
        self.grid = action_grid(self.stats)
        self.contract = ActionContract.bind(self.net, SUITE, SUITE, PINS["contract"])
        if self.net.vocab_size != STOP_ID or not self.net.is_loaded_in_4bit:
            raise ValueError("unexpected vocabulary or quantization")
        tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
        self.processor = PrismaticProcessor(
            PrismaticImageProcessor.from_pretrained(root, local_files_only=True), tokenizer
        )
        self.instruction = ""

    def predict_action(self, **kwargs):
        return self.net.predict_action(**kwargs, logits_processor=self.processors)

    def __call__(self, rgb, method, pulse):
        import torch

        from experiments.robot.openvla_utils import get_vla_action
        from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action

        if not self.instruction:
            raise ValueError("missing task instruction")
        log = TokenLog()
        edit = AxisDecoder(self.stats, method) if pulse and method in ("mass", "mask") else None
        self.processors = [edit, log] if edit else [log]
        change_view = pulse and method == "crop"
        image = crop(rgb, pulse) if change_view else rgb
        action = get_vla_action(
            self,
            self.processor,
            "openvla-7b",
            {"full_image": image},
            self.instruction,
            SUITE,
            center_crop=not change_view,
        )
        ids = torch.stack(log.ids).cpu().numpy()
        if ids.shape != (7,) or np.any(ids < FIRST_ID) or np.any(ids >= STOP_ID):
            raise ValueError(f"expected seven action IDs, received {ids}")
        if not np.allclose(action, self.grid[np.arange(7), ids - FIRST_ID], rtol=0, atol=1e-10):
            raise ValueError("disagreement between generated token IDs and policy action")
        expected = self.contract.expected_simulator(action.tolist())
        sim = invert_gripper_action(normalize_gripper_action(action, binarize=True)).tolist()
        self.contract.verify_simulator(expected, sim)
        return {"action": sim, "tokens": ids.tolist(), "intervention": edit.evidence if edit else []}
