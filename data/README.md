# Hyperspectral Anomaly Detection Datasets

All cubes are downloaded programmatically via `python data/download.py` and verified with SHA-256 checksums recorded in `data/checksums.json`.

## Sources, Reachability Notes, Citations, and Licenses

### 1. Airport–Beach–Urban (ABU)
- **Original Author Page:** `http://xudongkang.weebly.com/data-sets.html` (**Unreachable — HTTP 404** when verified on 2026-11-27).
- **Documented Public Mirror:** [`sxt1996/Airport-Beach-Urban-ABU`](https://github.com/sxt1996/Airport-Beach-Urban-ABU) (`abu-airport-1..4.mat`, `abu-beach-1..4.mat`, `abu-urban-1..5.mat`).
- **Sensor & Bands:** AVIRIS (~188–205 bands after water-absorption removal), cropped from JPL AVIRIS imagery with binary anomaly masks (`map`).
- **Citation:** X. Kang, X. Zhang, S. Li, K. Li, J. Li, and J. A. Benediktsson, *"Hyperspectral Anomaly Detection With Attribute and Edge-Preserving Filtering,"* IEEE Trans. Geosci. Remote Sens., vol. 55, no. 10, pp. 5600–5611, Oct. 2017.
- **License / Terms:** NASA/JPL AVIRIS public science imagery; cropped research benchmark shared for non-commercial academic evaluation.

### 2. San Diego (AVIRIS Airport)
- **Public Mirror:** [`yousefan/AED-algorithm/Data/San_Diego.mat`](https://github.com/yousefan/AED-algorithm/blob/master/Data/San_Diego.mat) (standard cropped anomaly benchmark) and [`huyanning/Hyperspectral-Anomaly-Detection`](https://github.com/huyanning/Hyperspectral-Anomaly-Detection) (400×400 full scene).
- **Sensor & Bands:** AVIRIS over San Diego Airport, California; noisy/water bands removed. Targets are parked aircraft.
- **Citation:** X. Kang et al., IEEE TGRS 2017; N. Huyan et al., *"Hyperspectral Anomaly Detection via Background and Potential Anomaly Dictionaries Construction,"* IEEE TGRS, 2018.
- **License / Terms:** NASA/JPL AVIRIS public science data for academic benchmarking.

### 3. HYDICE Urban
- **Public Source:** [`sxt1996/HYDICE`](https://github.com/sxt1996/HYDICE) (`HYDICE-urban.mat`, 80×100 pixels, 175 retained bands, 21 target vehicle pixels).
- **Sensor & Bands:** Hyperspectral Digital Imagery Collection Experiment (HYDICE), ~2 m spatial resolution, Michigan urban scene.
- **Citation:** N. R. Shah et al., *"Hyperspectral anomaly detection: a performance comparison of existing techniques,"* Int. J. Digital Earth, 15(1), 2078–2125, 2022; Z. Wu et al.
- **License / Terms:** Public academic research redistribution from ERDC / HYDICE benchmark collections.

### 4. Salinas Anomaly Benchmark (`Salians_syn`)
- **Original EHU Hosting:** `https://www.ehu.eus/ccwintco/uploads/a/a3/Salinas_corrected.mat` (**Unreachable — HTTP 403 Forbidden** when verified on 2026-11-27).
- **Documented Public Anomaly Mirror:** [`zephyrhours/Hyperspectral-Anomaly-Detection-LSUNRSORAD-and-LSAD-CR-IDW-`](https://github.com/zephyrhours/Hyperspectral-Anomaly-Detection-LSUNRSORAD-and-LSAD-CR-IDW-) (`Salians_syn.mat` and `Salians_syn_gt.mat`).
- **Important Caveat:** This anomaly-detection benchmark embeds synthetic anomaly spectra into the real AVIRIS Salinas Valley background (labeled accordingly in notebook evaluations).
- **Citation:** K. Tan et al., *"Anomaly Detection for Hyperspectral Imagery Based on the Regularized Subspace Method,"* Remote Sensing, 11(11), 1318, 2019.
- **License / Terms:** Public academic code/dataset release accompanying *Remote Sensing* (MDPI, CC BY 4.0 article license).

