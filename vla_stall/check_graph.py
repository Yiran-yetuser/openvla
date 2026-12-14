"""CPU-only unit check for the fixed schedule, or a two-image live CUDA smoke test."""

import argparse
import time
from pathlib import Path

from .graph import ENGINES, GraphPolicy, prepare_prompt, seven
from .libero import initial_states, setup, simulator
from .study import LAB, verify_grid


def cpu_check():
    """Use a tiny, randomly initialized text model to exercise HF's cached generation."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=30000,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=64,
                    eos_token_id=None,
                    pad_token_id=0,
                    _attn_implementation="sdpa",
                )
            )

        def forward(self, pixel_values, **kwargs):
            return self.model(**kwargs)

    torch.manual_seed(7)
    torch.set_num_threads(1)
    net = Tiny().eval()
    pixels = torch.zeros(1, 6, 16, 16)
    with torch.inference_mode():
        for prompt in ([1, 5, 7], [1, 6, 8, 29871], [1, 15, 99, 7, 98, 76]):
            inp = torch.tensor([prompt])
            ids, img = prepare_prompt(inp, torch.ones_like(inp), pixels)
            assert ids[0].tolist() == list(prompt if prompt[-1] == 29871 else [*prompt, 29871])
            expected = net.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=7, do_sample=False)
            assert torch.equal(expected[0, -7:], seven(net, ids, img))
            try:
                prepare_prompt(inp, torch.zeros_like(inp), pixels)
            except ValueError:
                pass
            else:
                raise AssertionError("padded prompt accepted")
    print("Tiny CPU Llama, unpadded prompts, all 21 generated token IDs match HF. No GPU claims.")


def smoke(lab):
    suite = setup(lab)
    verify_grid(suite, "dev")
    import torch

    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    policy = GraphPolicy(lab / "checkpoint")
    for task_id, state in [(0, 0), (0, 1), (2, 0), (0, 0)]:
        task = suite.get_task(task_id)
        policy.instruction = task.language
        with simulator(task, initial_states(task)[state]) as world:
            image, _ = world.observe()
        for pulse in (0, 1):
            reference = None
            for engine in ENGINES:
                policy.engine = engine
                start = time.perf_counter()
                out = policy(image, "mass", pulse)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000
                print(task_id, state, pulse, engine, round(ms, 2), "ms", out["tokens"], policy.captures, flush=True)
                if reference is None:
                    reference = out
                if out != reference:
                    raise ValueError("policy differs on smoke test")
    print("Live check passed. Peak CUDA allocation", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="compare the pinned CUDA model on development images")
    p.add_argument("--lab", type=Path, default=LAB)
    args = p.parse_args()
    if args.live:
        smoke(args.lab)
    else:
        cpu_check()
