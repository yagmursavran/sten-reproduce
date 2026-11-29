# Table 4 on Kaggle (WRN-16-8, CIFAR-10, 50% sparsity)

`wrn_table4_kaggle.ipynb` runs one pruning mode of `experiments/wrn_cifar10.py` on a free Kaggle GPU,
starting from the dense checkpoint in `results/wrn/dense/model.pt` (trained on a laptop, see
`notes/report_notes.md`). The notebook clones this repository, so it always uses the code on `master`.

## How to run
1. Kaggle: Create → New Notebook → File → Import Notebook → `wrn_table4_kaggle.ipynb`.
2. Session options: Accelerator = GPU T4 x2 (or P100), Internet = On (needs phone verification).
3. Cell 1: set `MODE` to `"oneshot"`, `"iterative"` or `"layerwise"`.
4. Optional: run cells 1-5 interactively; cell 5 measures ms/batch and estimates the run time.
5. Set `RUN_TIMING_TEST = False`, then Save Version → Save & Run All (Commit). The browser can be closed.
6. When the version has finished: Output tab → `wrn_<mode>_results.zip`. Unzip it into `results/`
   (it contains `wrn/<mode>_short/`).

## Settings (shortened budget, about 50 epochs per method)

| Mode | Schedule | Paper |
|---|---|---|
| one-shot | prune to 50% once, 50 epochs | 200 epochs |
| iterative | 10% → 50% in 5 stages, 10 epochs each | 75 epochs per stage |
| layer-wise | 17 prunable layers, 3 epochs each | 30 epochs per layer |

All modes: learning rate 0.01 (MultiStepLR, ×0.2 at 30/60/80% of each stage), batch size 16 (same as
the dense run; the paper uses 128 for fine-tuning), SGD with Nesterov momentum 0.9 and weight decay 5e-4 (as in
`wrn_cifar10.py`), STen `FixedMaskTensor` masked layout.

## Environment inside Kaggle
Kaggle's Python (3.13) is too new for torch 2.4.1 and dace 0.14.4, so cell 3 creates a separate
Python 3.10 virtual environment with `uv` and installs the same versions as on our laptop
(torch 2.4.1+cu121, torchvision 0.19.1, numpy 1.26.4, networkx 3.4.2, dace 0.14.4).
CIFAR-10 is downloaded from the official server with `wget -c` (resume and retry), because the server
is slow (about 100 KB/s, 15-30 minutes for 163 MB) and torchvision's own download stalled once.

## Runs

| Mode | Date | GPU | Time per batch | Total | Final test acc | Sparsity |
|---|---|---|---|---|---|---|
| dense (laptop, for reference) | committed 2026-11-28 | RTX 3050 Laptop | 40 ms (dense) | ~9 h, 200 epochs | 93.90% | 0% |
| one-shot | 2026-11-28 | Kaggle T4 | 102 ms | 5.0 h (4.5 h training) | 94.88% | 50.0% |
| iterative | 2026-11-28 | Kaggle T4 | 103 ms | 4.8 h (4.5 h training) | 94.24% | 50.0% |
| dense control (sparsity 0) | 2026-11-29 | Kaggle T4 | 104 ms | 4.8 h (4.5 h training) | 94.75% | 0.0% |
| layer-wise | 2026-11-29 | Kaggle T4 | 56 ms (mean; fewer sparse layers early) | ~2.7 h training | 94.55% | 50.0% |

Control run: `wrn_dense_control_kaggle.ipynb` is the one-shot notebook with `SPARSITY = 0.0`, i.e. the
dense model fine-tuned with exactly the one-shot schedule and the same STen masked layout, without
pruning. It separates the effect of pruning from the effect of the extra 50 epochs: all pruned models
end above the original dense model (93.90%), but within 0.51 points of this control.
