"""Where tensor math runs and how data reaches it.

Training does tensor math on one accelerator and nowhere else: a silent CPU
fallback hides a misconfigured run behind a 50x slowdown.  Data loading is the
only CPU work in the loop, and the loader workers are the only processes that
do it.

Checkpoints are the one place CPU tensors are wanted: a checkpoint written with
CUDA tensors cannot be loaded on a machine without a GPU, so every tensor is
moved to the CPU before it is written.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

#: ``cuda``, ``cuda:N`` or ``cpu``.  Anything else is a typo, not a device.
def resolve(name: str) -> torch.device:
    """Config string -> device, refusing a CUDA request that cannot be served."""
    text = name.strip()
    if text == "cpu":
        return torch.device("cpu")
    if text == "cuda" or text.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"device={text!r} was requested but CUDA is not available; "
                "set device = \"cpu\" explicitly to train without a GPU"
            )
        index = 0 if text == "cuda" else int(text.split(":", 1)[1])
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"device={text!r} was requested but only "
                f"{torch.cuda.device_count()} CUDA device(s) exist"
            )
        return torch.device(text)
    raise ValueError(f"unknown device {name!r}; use 'cuda', 'cuda:N' or 'cpu'")


def is_cuda(device: torch.device) -> bool:
    return device.type == "cuda"


def model_device(model: torch.nn.Module) -> torch.device:
    """Device the model's parameters live on, without assuming a parameter exists."""
    param = next(model.parameters(), None)
    if param is not None:
        return param.device
    buffer = next(model.buffers(), None)
    return torch.device("cpu") if buffer is None else buffer.device


def batch_to(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    """Move a batch to ``device``; async when the destination is the GPU."""
    if not is_cuda(device):
        return {k: v.to(device) for k, v in batch.items()}
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def cpu_state(obj: Any) -> Any:
    """Recursively detach to CPU so a checkpoint is portable."""
    if isinstance(obj, Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu_state(v) for v in obj)
    return obj


def configure_determinism(enabled: bool) -> None:
    """Make two runs with the same seed produce the same numbers.

    GPU kernels for convolution and matmul may pick a non-deterministic
    reduction order, and a long run amplifies that into visibly different
    metrics.  Deterministic algorithms cost a little speed on models this small
    and make an experiment matrix comparable.
    """
    torch.use_deterministic_algorithms(enabled)


def configure_threads(threads: int) -> None:
    """Pin the intra-op thread count.

    With a GPU the main process does almost no math, so the default (one thread
    per core) only adds synchronisation; loader workers get their own count.
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    torch.set_num_threads(threads)
