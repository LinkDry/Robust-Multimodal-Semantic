# ICME 2027 figures

## System architecture

`fig0-system-architecture.pdf` and its 300 DPI PNG preview share a 7.16 × 2.85 in artboard. The only raster element in the PDF is the center-cropped test photograph. The diagram shows inference with asymmetric heads. Red follows the joint summary from the two heads to the side slots; the muted text-link output shows an erasure, not a broken physical connection.

**Paper caption.** Each link transmits four local and four summary symbols with energy 8. Separate heads encode the joint image–text features into the two side payloads. When the text link is erased, the image link still carries evidence from both inputs. Training gives equal weight to classification losses for intact, image-erased, and text-erased reception.

**Method details (not labels in the diagram).** The two links share a total budget of 16 complex symbols and energy 16. Each local and side segment is separately power-normalized before transmission. The receiver zeros unavailable observations and concatenates the masked streams; it does not learn a gate. AWGN has unit gain; the Rayleigh experiment assumes perfect receiver CSI and applies scalar LMMSE equalization before masking. The training objective is $L_{\rm joint}=(L_{\rm intact}+L_{\rm img\text{-}erased}+L_{\rm txt\text{-}erased})/3$. In the shared-head ablation, the same joint input yields identical side payloads before the channel; that alternative is not a second stage of this diagram.

Regenerate with `python -B -m experiments.system_architecture_figure` from the repository root. The command uses the locked local Food-101 test cache, verified ZIP ranges, actual titles, and the stored predictions. The visual scorer selects a high-contrast test photo before looking up its recorded prediction (AWGN 12 dB, 4+4, seed 11, first draw, text link erased). Exact sample provenance is written under local `runs/upmc-food101/`.

## Results figures

**Reproduce (from the repository root).** Requires Python, Matplotlib and an installed Times New Roman font. Run when the final stage has written `results/upmc-food101/final/{metrics,summary,paired_ci}.csv` and the completion marker `audit.json`. The renderer verifies the completed full-test protocol and rejects missing, incomplete, duplicate, or inconsistent figure inputs (including Fig. 3 intervals) rather than silently substituting other data or fonts. No training or data downloads are performed.

```powershell
python -B -m experiments.food101_paper_figures
```

For a layout smoke test only:

```powershell
python -B -m experiments.food101_paper_figures --pilot --output "$env:TEMP/icme2027-figures-pilot"
```

Pilot PDFs and previews are explicitly stamped **PILOT SUBSETS** and cannot be written into the paper's `figures/` directory. The renderer exports vector PDFs with embedded TrueType fonts (`pdf.fonttype=42`) and 300 DPI PNGs at **3.45 in** (Fig. 1, one column) or **7.16 in** (Figs. 2–3, two columns). `sources.json` records source SHA-256 hashes, selected allocation, and the point-estimate frontier. `fig3-data.csv` records the plotted contrasts, their paired 95% intervals, and bootstrap units. Line identities use marker shapes and dash patterns; Fig. 3 instead distinguishes the methods with hatching and solid fill.

| Figure | Suggested caption and interpretation |
|---|---|
| `fig1-food101-pareto` | AWGN redundancy sweep on UPMC Food-101. Top-1 is averaged equally over −6/0/6/12 dB; mean erasure averages image and text outages. The connected points trace allocations, not continuous interpolation. Rings identify nondominated **point estimates on the plotted four-method grid**, not statistically significant dominance. Shared-head ablations are excluded. The allocation labels refer to each carrying link; single text repetition leaves the text link at 8+0. |
| `fig2-food101-snr` | Top-1 under AWGN and Rayleigh by SNR. The default final view uses 4+4 (choose 6+2 with `--snr-ratio 6+2`); mask-only is 8+0. The first two columns show no erasure and mean erasure; the last always shows **text erased**, not necessarily the minimum of the two outage scores. Pilot view is 6+2. Rayleigh uses the matched experiment's perfect-RX-CSI LMMSE setting and separately trained models. |
| `fig3-cross-dataset` | Independent within-dataset contrasts with paired 95% bootstrap error bars. `Mean erasure` averages all single-link erasures tested for that dataset (three for MOSEI, two for the image–text datasets); `Text erased` isolates text erasure. Each contrast is summary minus the strongest *available* repetition by mean test score for that endpoint, a descriptive comparison rather than a deployed test-selected policy. The filled `Ours` bars mark the distinct targeted method. No trend line, fitted relationship, or phase threshold is implied. |

**Fig. 3 interval provenance.** The paired resampling units are video ID for non-neutral MOSEI clips (2,000 draws), movie ID for MM-IMDb (1,000 draws; reused from the [archived Macro-F1 intervals](../results/mmimdb/bootstrap.json)), and decoded image pixels for final Food-101 (2,000 draws; pilot uses image ID). Intervals are conditional on the saved training seeds and evaluation draws, not adjusted for multiple comparisons or choosing the reference. The [archived intervals](../results/figure-ci/) allow regeneration without local predictions. With local predictions, regenerate them as follows:

```powershell
python -B -m experiments.food101_figure_intervals --output results/figure-ci/cross-dataset-final.csv
python -B -m experiments.food101_figure_intervals --pilot --output results/figure-ci/cross-dataset-pilot.csv
```

## Historical comparison for Fig. 3

The table below is the **archived pilot comparison**, not the full Food-101 result. The default renderer uses only final-stage Food-101 at 6+2 for this panel so it does not attribute a change in allocation to the summary. CMU-MOSEI and MM-IMDb remain historical results in either render mode. Scores are averaged over the three saved training seeds and four common SNRs (and the recorded matched noise draws); the strongest repeat is selected after averaging each endpoint, **not** per sample, seed, or SNR. Gain is in percentage points of the dataset's own metric.

| Dataset and metric | Best repeat used in both endpoints | Shared: mean / text | Targeted: mean / text |
|---|---|---:|---:|
| CMU-MOSEI, frozen BERT Acc-2 (non-neutral) | Text repeat (only repeat evaluated) | −0.36 / −0.60 | — |
| MM-IMDb, Macro-F1 | Symmetric repeat | −0.08 / −0.57 | — |
| UPMC Food-101 pilot, Top-1 | Symmetric repeat | +0.99 / −0.07 | +2.14 / +1.04 |

In the final render, the Food-101 panel uses **22,614** test examples. The original shared summary gains **+1.11 pp** in mean erasure and **+0.12 pp** in text erasure over symmetric repeat; targeted gains **+2.23 / +1.17 pp**, respectively. The shared summary's text-erasure point estimate changes sign relative to the pilot. The datasets differ in task, metric, encoders, budget (24 complex symbols on MOSEI versus 16 on the image–text tasks), erasure sets, and split coverage. MM-IMDb's Micro-F1 also changes which repeat is strongest. These experiments do not isolate modality complementarity or identify a monotonic trend or a phase transition.

## Fig. 1: scope of the full-test frontier

Targeted 4+4 is the sole point-estimate nondominated configuration **among the 13 plotted points only**. The broader AWGN ablation at 4+4 reverses any all-method claim:

| Head and objective (4+4) | No erasure Top-1 | Mean-erasure Top-1 | Text-erasure Top-1 |
|---|---:|---:|---:|
| Targeted, three-state loss | 60.24% | 48.09% | 46.83% |
| Shared, original loss | 60.41% | 48.61% | 47.28% |
| Shared, three-state loss | 61.20% | 49.28% | 47.94% |

Both shared variants beat targeted on both Fig. 1 axes as point estimates. The paired 95% interval for targeted minus shared/original on **no erasure** crosses zero (−0.17 pp [−0.37, +0.04]); targeted minus shared/three-state is **−0.96 pp [−1.16, −0.75]** on no erasure and **−1.19 pp [−1.34, −1.04]** on mean erasure. These are pointwise contrasts conditional on the fitted seeds and test draws, not a corrected frontier-level test.

**Source tables:** [MOSEI BERT metrics](../results/mosei-d/bert/metrics.csv), [MM-IMDb metrics](../results/mmimdb/link/metrics.csv), [Food-101 final-stage tables](../results/upmc-food101/final/). Pilot only: [AWGN allocation grid](../results/upmc-food101/pareto/by_seed_snr.csv), [original shared summary](../results/upmc-food101/link.csv), [Rayleigh sweep](../results/upmc-food101/rayleigh/sweep.csv).
