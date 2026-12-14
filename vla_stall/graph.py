"""Optional low-latency path for the pinned single-example OpenVLA policy.

Ordinary decisions have a fixed, seven-token shape. Capture the prefill and all
six cached continuations together. Intervention steps use the original decoder
so CPU decisions, posterior records and early abstention stay unchanged.
"""

import numpy as np

from .decoder import FIRST_ID, STOP_ID
from .libero import SUITE, Policy, TokenLog

ENGINES = ("reference", "eager", "graph")


def prepare_prompt(ids, attention, pixels):
    """Only unpadded, single prompts have the SDPA mask equivalence used here."""
    import torch

    if (
        ids.ndim != 2
        or ids.shape[0] != 1
        or ids.shape[1] < 2
        or ids.dtype != torch.long
        or attention.shape != ids.shape
        or not bool((attention == 1).all())
        or pixels.ndim != 4
        or pixels.shape[0] != 1
        or pixels.device != ids.device
    ):
        raise ValueError("requires one unpadded OpenVLA prompt and one image")
    # Match predict_action's special trailing token, without a CPU branch inside capture.
    if ids[0, -1].item() != 29871:
        ids = torch.cat((ids, ids.new_full((1, 1), 29871)), dim=1)
    return ids.contiguous(), pixels.contiguous()


def seven(net, ids, pixels):
    """One multimodal prefill, then six one-token calls with this action's KV cache only."""
    import torch

    cache = None
    output = []
    for _ in range(7):
        result = net(
            input_ids=ids,
            pixel_values=pixels,
            attention_mask=None,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        ids = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        cache = result.past_key_values
        output.append(ids)
    return torch.cat(output, dim=1)[0]


def dimensions(ids, pixels):
    return tuple((tuple(x.shape), x.dtype, x.device) for x in (ids, pixels))


class Captured:
    """One shape and one caller at a time. All static buffers outlive graph replay."""

    def __init__(self, net, ids, pixels):
        import torch

        if not ids.is_cuda or not pixels.is_cuda or net.training:
            raise ValueError("CUDA and eval mode are required")
        self.key = dimensions(ids, pixels)
        self.ids = ids.clone()
        self.pixels = pixels.clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=ids.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                seven(net, self.ids, self.pixels)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = seven(net, self.ids, self.pixels)

    def replay(self, ids, pixels):
        if self.key != dimensions(ids, pixels):
            raise ValueError("incompatible CUDA graph shape")
        # New words and pixels even when the lengths match. No visual/KV cache across decisions.
        self.ids.copy_(ids)
        self.pixels.copy_(pixels)
        self.graph.replay()
        return self.output.clone()


class GraphPolicy(Policy):
    """Drop-in policy for rollout.run. All engines share one immutable model."""

    engine = "graph"
    capture = None
    captures = 0

    def predict_action(self, **kwargs):
        if self.engine not in ENGINES:
            raise ValueError("unknown inference engine")
        if self.engine == "reference" or len(self.processors) != 1 or type(self.processors[0]) is not TokenLog:
            return super().predict_action(**kwargs)
        if (
            set(kwargs) != {"input_ids", "pixel_values", "attention_mask", "unnorm_key", "do_sample"}
            or kwargs["unnorm_key"] != SUITE
            or kwargs["do_sample"] is not False
            or self.net.training
        ):
            raise ValueError("only the pinned LIBERO greedy configuration is supported")
        ids, pixels = prepare_prompt(kwargs["input_ids"], kwargs["attention_mask"], kwargs["pixel_values"])
        if self.engine == "eager":
            tokens = seven(self.net, ids, pixels)
        else:
            if self.capture is None or self.capture.key != dimensions(ids, pixels):
                # Drop the previous pool before allocating another. Instructions can vary in length.
                self.capture = None
                self.capture = Captured(self.net, ids, pixels)
                self.captures += 1
            tokens = self.capture.replay(ids, pixels)
        arr = tokens.cpu().numpy()
        if arr.shape != (7,) or np.any(arr < FIRST_ID) or np.any(arr >= STOP_ID):
            raise ValueError("non-action token in fixed decoder")
        self.processors[0].ids.extend(tokens.unbind())
        # This lookup is checked by the inherited action contract and paired against HF.
        return self.grid[np.arange(7), arr - FIRST_ID]
