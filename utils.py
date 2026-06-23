"""Shared helpers added in this reproduction.

Why this file exists
--------------------
The original LogLLM code reports exact F1 scores (e.g. 0.997 on HDFS) but sets
*no random seed anywhere*, even though training relies on random minority
oversampling (`BalancedSampler` uses ``np.random.choice``). Without a fixed
seed the published numbers are not bit-for-bit reproducible. The paper's
Section 4 is titled "Using Our Code to Reproduce the Results", so deterministic
seeding is squarely on-topic.

It also centralises device selection. The original code hard-codes
``torch.device("cuda:0")`` in every entry point, which prevents running on a
different GPU index or on CPU for a quick smoke test. The paper itself notes
LogLLM "incurs the highest computational cost due to its large number of
parameters", so making the compute target explicit and configurable is a small
step toward easier, cheaper experimentation.
"""

import os
import random
import re

import numpy as np
import torch


def parse_prediction(text: str):
    """Map a free-text Llama answer to a binary label robustly.

    Lives here (not in eval.py) so it can be imported and unit-tested without
    loading the 8B Llama model — see ``demo/demo.py``.

    The original code used ``re.search(r'normal|anomalous')`` and took the first
    match. That has two problems:
      1. 'normal' is a substring of 'ab*normal*', so an "abnormal" answer was
         silently classified as NORMAL.
      2. With ``normal|anomalous`` the left-most occurrence wins regardless of
         meaning.
    Here we (a) check the 'anomal' stem first (covers 'anomalous'/'anomaly')
    and (b) match 'normal' only as a whole word. Returns 1 (anomalous),
    0 (normal), or None (unparseable).
    """
    t = text.lower()
    if re.search(r'anomal', t):
        return 1
    if re.search(r'\bnormal\b', t):
        return 0
    return None


def set_seed(seed: int = 42) -> None:
    """Seed every RNG LogLLM touches so runs are reproducible.

    Covers Python ``random``, NumPy (used by ``BalancedSampler``), and Torch
    (CPU + CUDA). ``PYTHONHASHSEED`` is set for completeness.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "cuda:0") -> torch.device:
    """Return ``prefer`` if it is a usable CUDA device, else fall back to CPU.

    Keeps the original default (``cuda:0``) so behaviour is unchanged on the
    authors' setup, while letting the code be selected onto another GPU or run
    on CPU without editing the source.
    """
    if prefer.startswith("cuda") and torch.cuda.is_available():
        return torch.device(prefer)
    if prefer.startswith("cuda"):
        print(f"[utils.get_device] CUDA not available; falling back to CPU "
              f"(requested '{prefer}').")
    return torch.device("cpu")
