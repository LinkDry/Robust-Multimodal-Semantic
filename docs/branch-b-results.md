# Branch B — CMU-MOSEI source-outage allocation

**Decision:** Do not build a scheduler on the strength of the TF-IDF pilot. The optimistic state-aware dev-grid policy improves on Equal but not on Fixed-Priority, which coincides with the best dev-selected SNR-agnostic schedule. This is a negative result for this codec, feature regime and grid, not an upper bound on all possible learned allocators.

## Held-out CMU-MOSEI results

Acc-2 (%) excludes neutral clips, MAE includes them. Entries are means over three trained codecs (seeds 11/29/47) and the listed states, not prediction ensembles. Worst state is the lowest Acc-2 or highest MAE across all 21 states, taken separately per metric and method.

| Source outage | Equal Acc-2 / MAE | Fixed-Priority Acc-2 / MAE | Dev-grid Oracle Acc-2 / MAE | Oracle − Fixed (pp / MAE) |
|---|---:|---:|---:|---:|
| Overall | 71.121 / 0.749589 | 71.344 / 0.745454 | 71.324 / 0.745460 | −0.020 / +0.000006 |
| Text (vision + audio) | 62.847 / 0.841453 | 62.847 / 0.841295 | 62.852 / 0.841286 | +0.005 / −0.000009 |
| Vision (text + audio) | 75.219 / 0.703686 | 75.595 / 0.697409 | 75.528 / 0.697622 | −0.067 / +0.000213 |
| Audio (text + vision) | 75.297 / 0.703628 | 75.591 / 0.697658 | 75.593 / 0.697472 | +0.003 / −0.000187 |
| Worst state | 62.836 / 0.841822 | 62.827 / 0.841369 | 62.846 / 0.841389 | Descriptive extrema |

- **Oracle vs Equal:** +0.203 pp Acc-2 (95% paired CI +0.098 to +0.306); −0.004129 MAE (−0.004941 to −0.003261).
- **Oracle vs Fixed-Priority:** −0.020 pp (−0.113 to +0.071); +0.000006 MAE (−0.000572 to +0.000520). Acc-2 deltas by seed are −0.001, −0.038 and −0.020 pp. The intervals resample whole test videos jointly across methods, states and trained seeds (2,000 draws, 675 clusters); they do not quantify training-seed or dev-selection uncertainty.
- **Actual schedule changes:** Oracle differs from Fixed-Priority in 12/21 states. Even restricted to these states, it gets −0.034 pp (−0.197 to +0.125) and +0.000010 MAE (−0.001000 to +0.000911). If text survives, Oracle keeps 12 uses for text when text is the degraded path, but gives text 6–8 when text is at 12 dB. If text is missing, it switches vision/audio from 4/12 to 6/10 in four states; the average improvement over Fixed-Priority is only +0.005 pp, and the MAE delta is about −0.000009. The mean within-state *dev* MAE range across the five allocations is 0.00023 without text, versus 0.01778 when vision is missing and 0.01769 when audio is missing.
- **The no-text comparison is weak from a recognition standpoint:** a constant positive classifier scores 62.855% on the test non-neutral subset. With text absent, each policy predicts positive on >99.97% of clips on average. Replacing text embeddings cannot directly restore evidence for an absent text stream. The [frozen-BERT follow-up](icme2027-branch-bd-decision.md) improved absolute scores when text survived but did not change the policy comparison.

## Protocol and budget

- Data: unchanged local pre-extracted splits and train-only fitted TF-IDF, as consumed by `experiments.mosei_pilot.load_splits`. Features are utterance-level text/vision/audio vectors (2048/35/74). Train/dev/test: 16,315/1,871/4,654 clips from 2,247/300/675 distinct videos, zero cross-split video overlap. Test has 3,629 non-neutral clips. Input file SHA-256 values and split counts are in `config.json`.
- Source outage is known: one stream sends nothing. In each outage, both survivor orientations of `(12, −6/0/6)` dB and `(12,12)` dB are monitored. Train each seed's single codec/decoder with a uniform random choice from these 21 joint states and five complementary allocations. Per-modality encoders generate phase-coded prefixes, the receiver reads the I/Q samples and active-slot mask, and the fusion head regresses sentiment. This is a lightweight task-oriented link, not a reproduction of T-DeepSC's temporal architecture.
- Actual transmit budget is 16 complex data uses with unit energy for every active symbol and zero energy for inactive/missing slots; hence expected and realized packet energy are both 16. Measured max absolute error is 1.91e-6 in both dev and test across seeds. Zero pilots; data plus pilots = 16. The Oracle assumes the quantized SNR condition is known at TX and allocation/slot ownership is conveyed to RX for free; there is no explicit SNR to the decoder, and no CSI, allocation signaling or feedback overhead in the results. This is intentionally optimistic.
- Common standard normal draws are indexed by sample, modality and symbol coordinate: overlapping prefixes see exactly the same AWGN for the same SNR and allocation-independent transmitted prefix. Noise seeds differ for dev and test but are shared across allocations and codec seeds within each split.
- **Equal:** 8/8. **Fixed-Priority:** 12/4 favoring the stronger available modality. Clean unimodal probes fit on train yield the ranking text > audio > vision by mean dev MAE (0.6711 / 0.7761 / 0.7796). **Dev-static:** per-outage 4/6/8/10/12 grid, minimum mean dev MAE across all seven SNR states; it exactly matches Fixed-Priority in this run. **Oracle:** same grid but independent minimum dev MAE for each outage × SNR state, averaged across codec seeds. All selections written to `frozen_schedule.csv` before any test scoring; no test-label-driven selection.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='2'
python -B -X utf8 -m unittest discover -s tests -p test_branch_b.py -v
python -B -u -X utf8 -m experiments.branch_b --data runs/pilot/data --output runs/branch-b/tfidf --device cuda --epochs 24 --probe-epochs 12 --batch 256 --seeds 11 29 47 --draws 2000 --limit 0
```

Run completed in 42.9 s on an RTX 5060 Ti, with PyTorch peak CUDA allocation 284 MiB (310 MiB reserved; excludes CUDA context and other processes). All 252 seed × policy × state Acc-2/MAE values were independently recomputed from the saved held-out predictions, and the Oracle's 21 choices were independently verified against its dev grid. See `runs/branch-b/tfidf/summary.json`, `test_aggregates.csv`, `test_by_state.csv`, `test_by_seed_state.csv`, and `test_paired_intervals.csv`; `dev_grid.csv`/`dev_grid_by_seed.csv` retain the full dev search.

For the frozen-BERT control, use the same command with a distinct `--output runs/branch-b/bert` and add `--bert-cache <cache-path>` (full data only). `experiments.branch_b` imports and calls `experiments.bert_text_cache.replace_text` only when the cache flag is set. The 284 MiB peak measures the TF-IDF pilot, not BERT extraction.
