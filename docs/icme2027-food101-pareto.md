# UPMC Food-101: AWGN redundancy allocation sweep

**The 4+4 targeted summary is the only nondominated point on both tested frontiers.** Relative to the 6+2 targeted anchor it adds **+0.56 pp** no-erasure, **+2.18 pp** mean-erasure, and **+3.51 pp** worst-erasure Top-1. This is a sweep over the tested grid, not evidence that 4+4 is globally optimal or would dominate under a different channel. No confidence interval or post-selection guarantee is implied by the point-estimate frontier.

Top-1 (%), equally weighted over seeds 11/29/47, AWGN −6/0/6/12 dB, and three noise draws. `Worst` is the lower of the two actual erasure-group means, not necessarily text.

| Local + extra | Method | No erasure | Image erased | Text erased | Mean erasure | Worst erasure |
|---|---|---:|---:|---:|---:|---:|
| 8+0 | Mask-only | 58.57 | 45.00 | 37.17 | 41.09 | 37.17 |
| 7+1 | Single text repeat | 57.90 | 44.73 | 39.95 | 42.34 | 39.95 |
| 7+1 | Symmetric repeat | 56.93 | 44.39 | 39.65 | 42.02 | 39.65 |
| 7+1 | Targeted summary | 58.67 | 46.41 | 40.79 | 43.60 | 40.79 |
| 6+2 | Single text repeat | 56.98 | 43.97 | 41.77 | 42.87 | 41.77 |
| 6+2 | Symmetric repeat | 55.77 | 44.65 | 42.35 | 43.50 | 42.35 |
| 6+2 | Targeted summary | 59.46 | 47.90 | 43.39 | 45.64 | 43.39 |
| 5+3 | Single text repeat | 56.94 | 44.42 | 43.67 | 44.05 | 43.67 |
| 5+3 | Symmetric repeat | 54.06 | 44.19 | 43.24 | 43.71 | 43.24 |
| 5+3 | Targeted summary | 58.90 | 47.38 | 44.77 | 46.07 | 44.77 |
| 4+4 | Single text repeat | 56.70 | 44.25 | 44.66 | 44.45 | 44.25 (image) |
| 4+4 | Symmetric repeat | 54.06 | 43.96 | 44.26 | 44.11 | 43.96 (image) |
| 4+4 | **Targeted summary** | **60.02** | **48.76** | **46.90** | **47.83** | **46.90** |

**Protocol.** Use the existing original-title frozen cache and the same 7,244/1,201/3,214 train/validation/test samples. Retrain each allocation with the unchanged Food-101 trainer and matching noise: both repeat baselines use the original loss, and targeted uses equally weighted no-erasure/image-erasure/text-erasure cross-entropy. Each transmitter spends eight complex symbols and energy eight per link before any erasure, including the link later erased. Both the number and energy of extra symbols are deducted from local transmission. The extra share is 12.5/25/37.5/50% of each carrying link; single text repetition changes only the image link (6.25/12.5/18.75/25% of the total). Both other summary/repeat methods use the same allocation on both links. Only the local projection widths and extra-head output widths change with allocation.

**Verification.** Per-sample correctness tensors for mask 8+0 and all three 6+2 anchors match the existing run exactly. On every test waveform across the 39 fits, the maximum absolute error for energy 16 is 3.82e−6 (rounded up), and the maximum segment energy error is 2.87e−6 (rounded up). All 468 seed/outage/SNR rows were independently recomputed from correctness tensors; nondominance was checked from exact counts before rounding. Peak PyTorch reserved memory for this process was 146 MiB.

- [Summary and Pareto flags](../results/upmc-food101/pareto/summary.csv) · [per-seed/SNR details](../results/upmc-food101/pareto/by_seed_snr.csv) · [transmit audit](../results/upmc-food101/pareto/audit.json)
- Per-sample correctness stays local in `runs/upmc-food101/pareto/correct.npz`.

```powershell
python -B -X utf8 -m experiments.food101_pareto --cache runs/upmc-food101/cache --reference runs/upmc-food101/raw-d-targeted/link.npz --output runs/upmc-food101/pareto-reproduce --results runs/upmc-food101/pareto-reproduce/tables
python -B -m unittest discover -s tests
```
