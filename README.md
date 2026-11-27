# Beyond Generation: Energy-Based Transformers for Verification-Driven Hyperspectral Anomaly Detection

Reproducible minor project proof-of-concept (**B.Tech ECE, Maharaja Agrasen Institute of Technology, Delhi**).  
**Team:** Tavish, Abhay Anand Jha, Utkarsh Jha · **Mentor:** Dr. Javed Ahmad

Instead of generating "normal" spectra and thresholding reconstruction residuals (autoencoders/GANs), we learn a scalar compatibility energy $E(X, S, A)$ over a Stage-1 LRSR-ADMM candidate subspace and locate anomaly map $A$ via projected Langevin energy minimization.

---

## Repository Structure
- `data/download.py`, `data/README.md` — Downloads public ABU, San Diego, HYDICE Urban, and Salinas datasets with SHA-256 verification (`data/checksums.json`).
- `src/` — Modular PyTorch + SciPy implementation (`data.py`, `lrsr_admm.py`, `energy.py`, `ebt.py`, `train.py`, `infer.py`, `baselines.py`, `fusion.py`, `metrics.py`).
- `notebooks/ebt_hyperspectral_proof.ipynb` — Complete 13-section verification notebook with saved outputs.
- `results/` — Real computed outputs (`metrics.json`, `tables/*.csv`, `figures/*.png`, `steps/step_*.png|npy`).
- `site/` — Static Next.js + TypeScript + Tailwind showcase built strictly from `results/`.

---

## Running the Notebook (`FAST_MODE` vs `FULL`)

1. **Create environment & install pinned dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Download and checksum datasets:**
   ```bash
   python data/download.py
   ```
3. **Execute notebook:**
   - **FAST_MODE (`FAST_MODE = True` in Section 1):** Runs 6 representative scenes across all 4 benchmark suites (`abu-airport-1`, `abu-beach-2`, `abu-urban-1`, `HYDICE-urban`, `San-Diego`, `Salinas-syn`), `24` EBT epochs, all 8 ablations, zero-shot transfer, SIMULATED fusion, and spatial scaling up to `250x250`.  
     - **Expected runtime:** ~3–5 minutes on CPU; ~45–60 seconds on a Colab T4 GPU.
   - **FULL Mode (`FAST_MODE = False` in Section 1):** Evaluates all 16 scenes (`abu-airport-1..4`, `abu-beach-1..4`, `abu-urban-1..5`, `San-Diego`, `HYDICE-urban`, `Salinas-syn`), `45` EBT epochs, and scaling up to `300x300`.  
     - **Expected runtime:** ~12–18 minutes on CPU; ~2–3 minutes on Colab T4 GPU.
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/ebt_hyperspectral_proof.ipynb --ExecutePreprocessor.timeout=900
   ```

---

## Known Gaps & Scientific Disclaimers
1. **CPU Local Verification:** Local execution ran without a CUDA GPU (`nvidia-smi` unavailable). Timing and memory measurements reflect CPU RSS/latency; `requirements.txt` is Colab T4 CUDA compatible.
2. **Simulated Thermal Channel:** Public benchmark suites (`ABU`, `San Diego`, `HYDICE`, `Salinas`) lack co-registered LWIR/thermal imagery. Section 10 fusion results use explicitly labeled **SIMULATED** thermal maps.
3. **Unreachable Original Dataset Pages:** Original university/author mirrors (`xudongkang.weebly.com` 404, `ehu.eus` 403) were unreachable; `data/download.py` uses documented community GitHub mirrors with SHA-256 verification.
4. **Salinas Anomaly Version:** `Salians_syn` contains synthetic anomalies embedded into real AVIRIS Salinas Valley backgrounds (`is_synthetic_target=True`).

