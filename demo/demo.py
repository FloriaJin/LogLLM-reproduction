"""Minimal, GPU-free demo of the LogLLM data path and our code changes.

The full LogLLM model needs Llama-3-8B + a CUDA GPU, which we do NOT run here.
But three parts are pure-CPU and are exactly where this reproduction's changes
live, so we exercise them on a tiny synthetic dataset:

  1. Regex preprocessing (CustomDataset)         -- real LogLLM code
  2. Seeded BalancedSampler                       -- reproducibility change
  3. parse_prediction answer parsing             -- the correctness bugfix

Run:  python demo/demo.py
(first run `python demo/make_synthetic_data.py` to create demo/synthetic.csv)
"""
import os
import re
import sys

import numpy as np

# make the repo root importable when run as `python demo/demo.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from customDataset import CustomDataset, BalancedSampler, replace_patterns
from utils import set_seed, parse_prediction

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'synthetic.csv')


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# --- The ORIGINAL (buggy) parser, kept here only for the comparison ---
def old_parse(text):
    """Reproduces the original eval.py logic: re.search(r'normal|anomalous')."""
    m = re.search(r'normal|anomalous', text, re.IGNORECASE)
    if m is None:
        return None
    return 1 if m.group().lower() == 'anomalous' else 0


def demo_preprocessing():
    section("1. Regex preprocessing (real LogLLM code)")
    samples = [
        "Received block blk_-160899 of size 91178 from 10.250.19.102",
        "Connection from 192.168.1.55:8080 failed on Mon Jan 3 12:44:01",
    ]
    for s in samples:
        print(f"  raw : {s}")
        print(f"  norm: {replace_patterns(s)}\n")
    print("  -> IPs, hex block ids, numbers, dates are masked to <*> so the")
    print("     encoder sees templates, not volatile values.")


def demo_sampler():
    section("2. Seeded BalancedSampler (reproducibility change)")
    ds = CustomDataset(DATA)
    labels = ds.get_label()
    print(f"  dataset: {(labels==0).sum()} normal / {(labels==1).sum()} anomalous "
          f"(anomaly ratio {labels.mean():.3f})")

    def sample_ratio(seed):
        set_seed(seed)
        sampler = BalancedSampler(ds, target_ratio=0.3, min_samples=200)
        idx = np.fromiter(iter(sampler), dtype=int)
        return idx, labels[idx].mean()

    idx_a, ratio_a = sample_ratio(42)
    idx_b, ratio_b = sample_ratio(42)   # same seed -> identical
    idx_c, _ = sample_ratio(7)          # different seed -> different order
    print(f"  balanced anomaly ratio after oversampling: {ratio_a:.3f} (target 0.30)")
    print(f"  seed=42 run #1 vs run #2 identical?  {np.array_equal(idx_a, idx_b)}")
    print(f"  seed=42 vs seed=7  identical?        {np.array_equal(idx_a, idx_c)}")
    print("  -> seeding makes the random oversampling reproducible; the original")
    print("     code set no seed, so the published F1 could not be reproduced.")


def demo_parsing():
    section("3. parse_prediction: the answer-parsing bugfix")
    # what Llama might actually emit; the tricky ones contain 'abnormal'
    answers = [
        "The sequence is normal.",
        "The sequence is anomalous.",
        "This looks abnormal to me.",          # <- contains 'normal' as substring
        "The behaviour is clearly abnormal.",   # <- ditto
        "It is not normal; likely an anomaly.", # mixed wording
        "I cannot tell.",                       # unparseable
    ]
    header = f"  {'model answer':45s} {'OLD':>6s} {'NEW':>6s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    def fmt(v):
        return {1: 'ANOM', 0: 'norm', None: '??'}[v]

    n_fixed = 0
    for a in answers:
        o, n = old_parse(a), parse_prediction(a)
        flag = ""
        if o != n:
            flag = "  <-- differs"
            n_fixed += 1
        print(f"  {a:45s} {fmt(o):>6s} {fmt(n):>6s}{flag}")
    print(f"\n  -> NEW differs from OLD on {n_fixed} case(s). The 'abnormal' answers")
    print("     were mislabeled 'norm' by the original substring match; the fix")
    print("     checks the 'anomal' stem first and matches 'normal' as a whole word.")


if __name__ == '__main__':
    if not os.path.exists(DATA):
        print(f"Missing {DATA}. Run: python demo/make_synthetic_data.py")
        sys.exit(1)
    demo_preprocessing()
    demo_sampler()
    demo_parsing()
    section("Done")
    print("  Note: the BERT/Llama forward pass is intentionally NOT run here")
    print("  (needs Llama-3-8B + CUDA). This demo covers the CPU-only data path")
    print("  and the parsing logic, which is where this reproduction's changes are.")
