# LogLLM — Reproduction & Code-Quality Improvements

> This is a **reproduction project**, not the original authors' official repository. It mirrors [guanwei49/LogLLM](https://github.com/guanwei49/LogLLM) and applies a set of **code-only** changes. **No model was trained or evaluated here** — every change is justified by static reasoning and is grounded in a weakness either stated in the original paper or exposed by the original code's own "reproduce our results" workflow.

---

## 1. Source & Attribution

- **Original code**: [guanwei49/LogLLM](https://github.com/guanwei49/LogLLM) (MIT License, © 2025 guanwei)
- **Paper**: *LogLLM: Log-based Anomaly Detection Using Large Language Models* — [arXiv:2411.08561](https://arxiv.org/abs/2411.08561)
- The original README is preserved verbatim as [`README_UPSTREAM.md`](README_UPSTREAM.md).

**Method in one paragraph**: LogLLM detects anomalies in log *sequences*. Each log message is preprocessed with regexes (no traditional parser), embedded by **BERT**, projected into **Llama-3-8B**'s embedding space by a small linear **projector**, and Llama is asked "Is this sequence normal or anomalous?". Both encoders are fine-tuned with **QLoRA** (4-bit) in a **3-stage** schedule. Reported avg-F1 is 0.959 across HDFS / BGL / Liberty / Thunderbird.

---

## 2. Where the weaknesses come from

The paper has **no explicit "Limitations" or "Future Work" section**. So instead of inventing limitations, we anchored each change to one of three concrete sources:

- **(P) Stated in the paper.** From the results discussion: *"it also incurs the highest computational cost due to its large number of parameters."*
- **(A) Studied in the paper's ablation.** The sensitivity to **β**, the minority-class oversampling ratio: *"when β is between 10% and 80%, the variation in the F1-score is no more than 0.07."* In the code β is the hard-coded `min_less_portion = 0.3`.
- **(R) Exposed by the code itself.** The paper's Section 4 is literally *"Using Our Code to Reproduce the Results"*, yet the released code makes reproduction hard: absolute paths (`/mnt/public/gw/...`), a hard-wired `cuda:0`, and **no random seed anywhere** despite reporting exact F1 scores and using random oversampling.

---

## 3. What we changed, and why

> Principle: **no blind fork-copy.** Changes are minimal, backward-compatible by default, and do not alter the method. Each maps to a weakness tagged **(P) / (A) / (R)** above.

| # | File(s) | Change | Why (grounded in) |
|---|---------|--------|-------------------|
| 1 | `eval.py` (`parse_prediction`) | **Bug fix in answer parsing.** The original `re.search(r'normal\|anomalous')` matches `normal` *inside* `ab`**`normal`** and takes whichever label appears first. We check the `anomal` stem first, then `normal` as a **whole word** (`\bnormal\b`). | **(R)** Correctness. The whole pipeline ends in parsing Llama's free text; an `abnormal`/`is not normal` style answer was silently scored as **normal**, corrupting precision/recall. |
| 2 | `utils.py` (new), `train.py`, `eval.py`, `prepareData/session_window.py` | **Deterministic seeding** (`set_seed`: Python/NumPy/Torch + `random_state` on the HDFS shuffle). | **(R)** The paper reports exact numbers; the code seeds nothing while `BalancedSampler` uses `np.random.choice` and HDFS splitting uses `df.sample()`. Without this, the published F1 is not reproducible. |
| 3 | `train.py`, `eval.py` | **Argparse** for paths, dataset, device, batch sizes, LRs, epochs, seed. Repo-relative defaults; HF ids as fallbacks. Removes absolute `/mnt/public/gw/...` paths. | **(R)** A fresh checkout could not run without editing source — directly undermines the "reproduce our results" section. |
| 4 | `train.py` (`--min_less_portion`) | Expose **β** as a CLI flag instead of a module constant. | **(A)** The paper ablates β; making it a flag turns that ablation into a one-line sweep instead of source edits. |
| 5 | `model.py` (`build_bnb_config`, `quantize=` param), `utils.py` (`get_device`) | **Optional 4-bit quantization** and **device selection with CPU fallback** (instead of a hard-wired `cuda:0` + always-on bitsandbytes). | **(P)** The paper calls out LogLLM's high compute cost; bitsandbytes is CUDA-only, so the original code is locked to one quantized-GPU path. This makes the compute target explicit and lets the code load on other GPUs / CPU for smoke tests. |
| 6 | `prepareData/sliding_window.py`, `session_window.py` | **Argparse** for data dir / log name / line ranges; **consistent imports** (`try prepareData.helper except helper`) so both window scripts run the same way (`python -m prepareData.<script>`). | **(R)** `sliding_window.py` used `from helper import` while `session_window.py` used `from prepareData.helper import` — they could not both be launched as the README describes. |

### Notes / honesty about scope
- These are **engineering and reproducibility** improvements plus **one genuine correctness bug** (#1). They do **not** change the model architecture, the 3-stage training, or the loss — so they should not change the paper's reported accuracy, only make it reproducible and the code runnable.
- **Not run here.** Training/evaluating LogLLM needs Llama-3-8B + a CUDA GPU; per the task this repo is a code-only reproduction. All files pass `python -m py_compile`; runtime behavior on default args is unchanged from upstream.
- The CPU path (change #5) is intended for **smoke-testing the plumbing**, not for full runs — Llama-3-8B in fp on CPU is impractical, and `bitsandbytes` is unavailable there (hence `--no_quantize`).

---

## 4. Example usage (unchanged behavior by default)

```bash
# Data prep (paths are now flags, not hard-coded)
python -m prepareData.session_window --data_dir /path/to/HDFS_v1 --seed 42
python -m prepareData.sliding_window --data_dir /path/to/BGL --log_name BGL.log

# Train (defaults match the paper; β and seed are now exposed)
python train.py --dataset_name BGL --bert_path /path/bert-base-uncased \
    --llama_path /path/Meta-Llama-3-8B --min_less_portion 0.3 --seed 42

# Evaluate (robust answer parsing + reproducible seed)
python eval.py --dataset_name BGL --bert_path /path/bert-base-uncased \
    --llama_path /path/Meta-Llama-3-8B --seed 42
```

---

## 5. Minimal demo (no GPU, no Llama download)

The full model needs Llama-3-8B + CUDA, but the parts this reproduction changed
are pure-CPU. `demo/` runs them on a tiny synthetic dataset:

```bash
python demo/make_synthetic_data.py   # writes demo/synthetic.csv (200 seqs)
python demo/demo.py
```

It exercises three things and prints the result:
1. **Regex preprocessing** (real `CustomDataset` code) — masks IPs / block ids / numbers / dates to `<*>`.
2. **Seeded `BalancedSampler`** — shows that `seed=42` gives byte-identical oversampling across runs (and differs at `seed=7`), i.e. the reproducibility fix works.
3. **`parse_prediction`** — compares the original parser vs. the fixed one on realistic Llama answers. Sample output:

```
  model answer                                     OLD    NEW
  -----------------------------------------------------------
  The sequence is anomalous.                      ANOM   ANOM
  This looks abnormal to me.                      norm     ??  <-- differs
  It is not normal; likely an anomaly.            norm   ANOM  <-- differs
```

The original substring match labels `abnormal` / `not normal … anomaly`
answers as **normal**; the fix catches the `anomal` stem first and matches
`normal` only as a whole word. (`parse_prediction` was moved into `utils.py`
so it is importable and testable without loading the 8B model.)

---

See [`README_UPSTREAM.md`](README_UPSTREAM.md) for the original dataset tables, environment setup, and result tables.
