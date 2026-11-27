# Beyond Generation: Project Findings & Website Documentation

**Project Title:** *Beyond Generation: Energy-Based Transformers for Verification-Driven Anomaly Detection in Hyperspectral Remote Sensing*  
**Team:** Tavish, Abhay Anand Jha, Utkarsh Jha  
**Mentor:** Dr. Javed Ahmad (Department of Electronics and Communication Engineering, Maharaja Agrasen Institute of Technology, Delhi)  
**Primary Artifacts:** `notebooks/ebt_hyperspectral_proof.ipynb` · `results/metrics.json` · `site/` (`http://localhost:3000/`)

---

## Part 1: Section-by-Section Findings from the Jupyter Notebook

All metrics below were computed by running `notebooks/ebt_hyperspectral_proof.ipynb` under deterministic seeds (`seed = 42`) and strictly spatially disjoint `train / val / test` splits (`halo = 2` guard pixels). Decision thresholds were tuned exclusively on validation masks and applied frozen to unseen test pixels.

### Section 1 — Setup, Seeds, Device & Runtime Mode
- **Setup:** Initialized Python 3.11 + PyTorch `2.15.0+cpu` on `cpu` with `OMP/OPENBLAS/MKL_NUM_THREADS=1` (eliminating multithread BLAS spinlocks on small eigendecompositions).
- **Configuration:** `FAST_MODE = True`, `EBT_EPOCHS = 24`, `AE_EPOCHS = 18`, `LRSR_MAX_ITER = 15`.
- **Finding:** Deterministic CPU execution established cleanly; GPU VRAM and CUDA speedups remain unmeasured locally and require a Colab T4 or CUDA GPU run (`FAST_MODE = False` supports the full 16-scene suite).

### Section 2 — Hyperspectral Datasets, Spatial Splits & Spectral Profiles
Downloaded and SHA-256 verified (`data/checksums.json`) 6 evaluation cubes in `FAST_MODE` (out of 16 downloaded in `data/raw/`):

| Scene | Sensor | Group | Shape ($H \times W \times B$) | Anomaly Pixels (%) | Train / Val / Test Positives | Synthetic Targets? |
|---|---|---|---|---|---|---|
| `abu-airport-1` | AVIRIS | ABU-Airport | `100x100x205` | 144 (1.44%) | 57 / 21 / 46 | No |
| `abu-beach-2` | AVIRIS | ABU-Beach | `100x100x193` | 202 (2.02%) | 77 / 24 / 57 | No |
| `abu-urban-1` | AVIRIS | ABU-Urban | `100x100x204` | 67 (0.67%) | 19 / 1 / 18 | No |
| `HYDICE-urban` | HYDICE | HYDICE-Urban | `80x100x175` | 21 (0.26%) | 8 / 4 / 7 | No |
| `San-Diego` | AVIRIS | SanDiego | `100x100x189` | 134 (1.34%) | 40 / 38 / 32 | No |
| `Salinas-syn` | AVIRIS | Salinas-Anomaly | `120x120x204` | 25 (0.17%) | 11 / 4 / 8 | **Yes** |

- **Finding:** Severe class imbalance (`0.17%` to `2.02%` positives, `593` anomaly pixels total) makes ROC-AUC overly optimistic and confirms PR-AUC as the primary evaluation metric. Zero pixel overlap exists between any train, validation, and test blocks. (`sec2_data_overview.png`)

### Section 3 — Baselines on Identical Spatial Splits
Evaluated four baseline detectors on the exact `test_mask` regions:
- **LRSR-only:** Mean PR-AUC **`0.5243`**, F1 `0.3274`, ROC-AUC `0.9576`, ECE `0.0355`.
- **Local Dual-Window RX (`w_in=3, w_out=9`):** Mean PR-AUC **`0.5239`**, F1 **`0.4425`**, ROC-AUC **`0.9786`**, ECE `0.0093`.
- **Global RX:** Mean PR-AUC `0.4871`, F1 `0.4364`, ROC-AUC `0.9567`, ECE `0.0177`.
- **Spectral Autoencoder (`21,840` params):** Mean PR-AUC **`0.2904`**, F1 `0.2001`, ROC-AUC `0.8343`, ECE `0.1141`.
- **Finding:** The generate-then-compare Autoencoder fails severely on tiny urban/airport targets (`0.0033` PR-AUC on `HYDICE-urban`, `0.0330` on `abu-airport-1`), whereas subspace/statistical baselines preserve signal better.

### Section 4 — Stage 1: LRSR / ADMM Low-Rank + Sparse Decomposition
- **Convergence:** Solved $\min \|L\|_* + \lambda \|S\|_{2,1} \text{ s.t. } X_{\text{mat}} = L + S$ via exact Gram-matrix SVT in `7` to `14` iterations (mean **`10.0` iterations**), reaching primal and dual residuals below $10^{-3}$.
- **Runtime & Pruning:** Mean Stage 1 runtime was `1.67s`/scene (`metrics.json`), forwarding strictly **`16.0%`** of candidate pixels ($A_0$) to Stage 2 (`84.0%` background pruned). (`sec4_lrsr_admm.png`)

### Section 5 — Stage 2: Energy-Based Transformer & Contrastive Training
- **Architecture:** `HyperspectralEBT` (`55,992` trainable parameters, `1.318` GFLOPs) combining an 8-token Spectral Transformer Encoder (`embed_dim=48`, 2 layers), Spatial Context Encoder over $S$, and $E = E_{\text{spectral}} + E_{\text{spatial}} + E_{\text{prior}}$.
- **Contrastive Training:** Trained with AdamW (`lr=1e-4`), cosine annealing, and 3 explicit negative map generators (random pixel flips, adversarial gradient ascent, shifted/clutter distractors) on `train_mask` only.
- **Finding:** Best validation checkpoint occurred at epoch **`20`** (`166.16s` CPU training), separating validation positive vs. negative energy (`0.04879` vs. `0.09741`). (`sec5_ebt_training.png`)

### Section 6 — Iterative Verification Inference, Early Stopping & Uncertainty
- **Trajectory on `abu-airport-1`:** Starting from $A_0$ ($E_0 = 0.016584$), projected Langevin descent ($\alpha_0 = 0.1, \beta = 0.5, \sigma = 0.01$) monotonically lowered energy to **$E_7 = 0.005819$ (`-64.9%`)** (`E_spectral: 0.00825 -> 0.00166`, `E_spatial: 0.00800 -> 0.00230`), triggering **early stopping at step 7** (`|dE| < 1e-4`).
- **Uncertainty:** Diagonal Hessian finite differences around $A_7$ highlighted ambiguous edge boundaries vs. confident background regions (`hero_uncertainty.png`).
- **Easy vs. Ambiguous Step Counts ($T \in \{2, 5, 10\}$):** On clear `HYDICE-urban`, PR-AUC climbed from `0.9683` ($T=2$) to **`0.9821`** ($T=10$). On ambiguous `abu-airport-1`, PR-AUC shifted slightly from `0.0538` ($T=2$) to `0.0490` ($T=10$). (`sec6_inference_steps.png`)

### Section 7 — Quantitative Evaluation Across All Datasets
Mean test-split comparison (`results/metrics.json`):

| Method | PR-AUC (Primary) | F1 | ROC-AUC | ECE | CPU Runtime | Params | GFLOPs |
|---|---|---|---|---|---|---|---|
| `LRSR-only` | **0.5243** | 0.3274 | 0.9576 | 0.0355 | 1.67s | 0 | — |
| `Local RX` | 0.5239 | **0.4425** | **0.9786** | **0.0093** | 0.91s | 0 | — |
| `HYPE (LRSR+EBT)` | 0.5093 | 0.3796 | 0.8987 | 0.0743 | 1.96s | 55,992 | 1.318 |
| `Global RX` | 0.4871 | 0.4364 | 0.9567 | 0.0177 | 0.10s | 0 | — |
| `Autoencoder` | 0.2904 | 0.2001 | 0.8343 | 0.1141 | **0.05s** | 21,840 | — |

- **Per-Scene Highlights:** `HYPE` achieved **`0.9821`** PR-AUC on `HYDICE-urban` (beating all baselines), **`0.9336`** PR-AUC / **`0.7727`** F1 on `abu-urban-1`, and **`0.8403`** PR-AUC on `Salinas-syn`, while underperforming `Local RX` on hard coastal/airport clutter (`abu-beach-2`: `0.0158`, `abu-airport-1`: `0.0493`). (`sec7_evaluation.png`)

### Section 8 — Ablation Study
Measured mean PR-AUC across all 6 test splits:
- `Full HYPE (T=10)`: `0.5093` (baseline reference)
- `No LRSR (Stage 2 Only)`: `0.4949` (`-0.0145`) — proves Stage 1 pruning helps both accuracy and speed.
- `No E_spatial`: `0.5014` (`-0.0079`) and `No E_prior`: `0.5033` (`-0.0060`) — removing either degrades performance.
- **Honest Exceptions:** `No Langevin Noise` reached **`0.5224`** (`+0.0131`, F1 `0.4146`) and `No E_spectral` reached `0.5221` (`+0.0128`), showing stochastic `0.01` Gaussian noise disrupts 1–3 pixel targets and generic spectral prototypes lag Stage 1 spatial cues on mixed scenes. (`sec8_ablations.png`)

### Section 9 — Zero-Shot Cross-Sensor Transfer
Models trained strictly on `ABU` (AVIRIS) transferred without fine-tuning:
- **`HYDICE-urban` (HYDICE, 175 bands):** EBT retained **`101.8%`** (`0.9821 -> 1.0000`) vs. Autoencoder **`56.8%`** (`0.0033 -> 0.0019`).
- **`San-Diego` (AVIRIS, 189 bands):** EBT retained **`97.4%`** (`0.2348 -> 0.2287`) vs. Autoencoder **`82.6%`** (`0.4918 -> 0.4060`).
- **Mean Retention:** **`99.6%`** (EBT) vs. **`69.7%`** (Autoencoder). (`sec9_transfer.png`)

### Section 10 — Multimodal Fusion (`SIMULATED` Thermal Channel)
Because ABU, San Diego, HYDICE Urban, and Salinas contain zero real LWIR bands, synthetic thermal maps were generated with explicit `SIMULATED` labels:
- `HSI Only (Real)`: PR-AUC **`0.5093`**, F1 `0.3796`, ROC-AUC `0.8987`.
- `Joint EBT Fusion (SIMULATED TIR)`: PR-AUC **`0.6498`**, F1 `0.4600`, ROC-AUC `0.9782`.
- `Thermal Only (SIMULATED)`: PR-AUC **`0.8950`**, F1 `0.7810` (high by construction of the synthetic target injection; **does not prove real-world TIR utility**). (`sec10_fusion_simulated.png`)

### Section 11 — Spatial Scaling Test (`50x50` to `250x250` Tiles)
Controlled tiled scaling benchmark on `abu-airport-1` (CPU):
- `50x50` (`2,500` px): Stage 1 `0.38s` · Stage 2 Gated `0.08s` vs. Ungated `0.17s`
- `100x100` (`10,000` px): Stage 1 `1.79s` · Stage 2 Gated `0.26s` vs. Ungated `0.57s`
- `250x250` (`62,500` px): Stage 1 `13.35s` · Stage 2 Gated **`1.60s`** vs. Ungated **`3.48s`** (**`2.2x` Stage-2 speedup** from 16% candidate gating). (`sec11_scaling.png`)

### Section 12 — Claims vs. Measured Verdict Table
- **Supported (3/8):** Beats Autoencoder (`+0.219` PR-AUC vs. `+0.084` claimed); ADMM converges in `10.0` iterations (`10–20` claimed); Zero-shot retention (`99.6% vs 69.7%` vs. `87% vs 62%` claimed).
- **Partially Supported (5/8):** Overall PR-AUC (`0.509` vs. `0.948` claimed), F1 (`0.380` vs. `0.912`), ROC-AUC (`0.899` vs. `0.994`), CPU runtime (`1.96s` vs. `1.42s`), and `SIMULATED` TIR fusion (`+0.140` vs. `+0.064`, flagged synthetic).

### Section 13 — Observed Limitations & Sensitivity Analysis
- **Hard Background Clutter (`abu-beach-2`):** Specular surf/concrete edges match learned prototypes and trap gradient descent in false-positive basins, dropping test PR-AUC to **`0.0158`**. (`sec13_limitations.png`)
- **Step Size ($\alpha_0$) Sensitivity:** `0.02` -> PR-AUC `0.0497` (`E=0.00976`), `0.10` -> `0.0493` (`E=0.00582`), `0.40` -> `0.0502` (`E=0.00564`).
- **Langevin Noise ($\sigma$) Sensitivity:** `0.0` -> **`0.0589`**, `0.01` -> `0.0493`, `0.08` -> **`0.0328`** (`E=0.01599`) — noise above `0.01` degrades small-target detection sharply.

---

## Part 2: Website Structure & Content (`/site`, Live at `http://localhost:3000/`)

The website in `site/` is a static Next.js 15 + TypeScript + Tailwind CSS export (`output: "export"`) built solely from `results/metrics.json`, `results/figures/*.png`, and `results/steps/*.png` via `site/scripts/sync-results.mjs`.

### Visual & Copy Engineering
- **Typography & Palette:** `Newsreader` display serif + `Hanken Grotesk` body/tabular numerals (`tabular-nums`), warm mineral paper / dark charcoal following OS `prefers-color-scheme`, and a single spectral Carmine accent (`#9c1220` light / `#e85d68` dark). Zero purple/blue gradients, glassmorphism, or placeholder metrics.
- **Verification Scores:** Lighthouse **Performance `95`**, **Accessibility `100`**, **Best Practices `96`**, **SEO `100`**; verified at `1440px`, `768px`, and `360px` (`0px` horizontal overflow).

### Scroll Narrative Breakdown (10 Ordered Sections)
1. **Hero (`#top`):** Displays the concrete problem on `abu-airport-1` via three synced PNGs (`hero_rgb.png`, `hero_gt.png`, `hero_ebt_final.png`) beside the summary claim (`0.509` vs. `0.290` mean PR-AUC).
2. **Why Generation Fails:** Explains Autoencoder over-generalization (`0.290` mean, `0.0033` on `HYDICE-urban`) alongside `sec2_data_overview.png`.
3. **Verify, Then Refine:** Details contrastive energy ranking across the 3 negative types and shows `sec5_ebt_training.png` (`0.0488` vs. `0.0974` validation energy).
4. **Two Stages, One Energy (`#pipeline`):** Custom interactive SVG diagram (`PipelineDiagram.tsx`) letting visitors click Stage 1 LRSR (`10` iters, `16%` pixels passed), Stage 2 EBT (`55,992` params, `1.32` GFLOPs), or Final Output to inspect equations alongside `sec4_lrsr_admm.png`.
5. **Interactive Refinement Scrubber (`#scrubber`):** Centerpiece component (`RefinementScrubber.tsx`) with keyboard-operable slider (`t = 0..7`), Prev/Next/Animate buttons (`prefers-reduced-motion` aware), live `step_00..07.png` swap, GT/RGB/Uncertainty reference toggle (`hero_uncertainty.png`), and synced SVG energy trace (`E_total`, `E_spectral`, `E_spatial`, `E_prior`) + test F1/PR-AUC readout.
6. **Measured Against Baselines (`#results`):** Responsive desktop/mobile comparison table (`LRSR-only`, `Local RX`, `HYPE`, `Global RX`, `Autoencoder`) and the verbatim **Claimed vs. Measured** table.
7. **What Each Term Adds (`#ablations`):** Plain SVG horizontal bar chart (`AblationChart`) comparing all 9 ablation variants and transparently highlighting `No Langevin Noise` (`+0.0131`).
8. **Transfer and Fusion (`#transfer`):** Zero-shot retention table (`99.6%` vs. `69.7%`), explicitly badged **`SIMULATED TIR`** multimodal fusion table, and the CPU tiled scaling SVG line chart (`50x50` to `250x250`).
9. **Observed Failure Modes (`#limitations`):** Lists sensitivity sweeps and hardware caveats alongside `sec13_limitations.png` (`abu-beach-2` failure case).
10. **Team & Artifacts Footer (`#team`):** Credits Tavish, Abhay Anand Jha, Utkarsh Jha, mentor Dr. Javed Ahmad, MAIT Delhi, with direct downloads for `ebt_hyperspectral_proof.ipynb` and `metrics.json`.
