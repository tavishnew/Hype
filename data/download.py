"""
Download and verify public hyperspectral anomaly detection datasets.
Records SHA-256 checksums in data/checksums.json and logs unreachable original URLs
alongside verified community GitHub mirrors.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import requests
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
CHECKSUM_FILE = ROOT / "checksums.json"

DATASETS = {
    # ABU (Airport-Beach-Urban) — Original http://xudongkang.weebly.com/data-sets.html returned HTTP 404
    "abu-airport-1.mat": {
        "group": "ABU-Airport",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-airport-1.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-airport-2.mat": {
        "group": "ABU-Airport",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-airport-2.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-airport-3.mat": {
        "group": "ABU-Airport",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-airport-3.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-airport-4.mat": {
        "group": "ABU-Airport",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-airport-4.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-beach-1.mat": {
        "group": "ABU-Beach",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-beach-1.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-beach-2.mat": {
        "group": "ABU-Beach",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-beach-2.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-beach-3.mat": {
        "group": "ABU-Beach",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-beach-3.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-beach-4.mat": {
        "group": "ABU-Beach",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-beach-4.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-urban-1.mat": {
        "group": "ABU-Urban",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-urban-1.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-urban-2.mat": {
        "group": "ABU-Urban",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-urban-2.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-urban-3.mat": {
        "group": "ABU-Urban",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-urban-3.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-urban-4.mat": {
        "group": "ABU-Urban",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-urban-4.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    "abu-urban-5.mat": {
        "group": "ABU-Urban",
        "url": "https://raw.githubusercontent.com/sxt1996/Airport-Beach-Urban-ABU/master/abu-urban-5.mat",
        "original_url": "http://xudongkang.weebly.com/data-sets.html (HTTP 404)",
    },
    # San Diego (AVIRIS cropped benchmark)
    "San_Diego.mat": {
        "group": "SanDiego",
        "url": "https://raw.githubusercontent.com/yousefan/AED-algorithm/master/Data/San_Diego.mat",
        "original_url": "AVIRIS JPL / AED-algorithm benchmark",
    },
    # HYDICE Urban
    "HYDICE-urban.mat": {
        "group": "HYDICE-Urban",
        "url": "https://raw.githubusercontent.com/sxt1996/HYDICE/master/HYDICE-urban.mat",
        "original_url": "ERDC / sxt1996 HYDICE benchmark",
    },
    # Salinas Anomaly Detection (Synthetic target embedded in real Salinas scene; EHU 403 fallback)
    "Salians_syn.mat": {
        "group": "Salinas-Anomaly",
        "url": "https://raw.githubusercontent.com/zephyrhours/Hyperspectral-Anomaly-Detection-LSUNRSORAD-and-LSAD-CR-IDW-/master/Salians_syn.mat",
        "original_url": "https://www.ehu.eus/ccwintco/uploads/a/a3/Salinas_corrected.mat (HTTP 403)",
    },
    "Salians_syn_gt.mat": {
        "group": "Salinas-Anomaly",
        "url": "https://raw.githubusercontent.com/zephyrhours/Hyperspectral-Anomaly-Detection-LSUNRSORAD-and-LSAD-CR-IDW-/master/Salians_syn_gt.mat",
        "original_url": "https://www.ehu.eus/ccwintco/ (HTTP 403)",
    },
}

FAST_SUBSET = [
    "abu-airport-1.mat",
    "abu-beach-1.mat",
    "abu-urban-1.mat",
    "San_Diego.mat",
    "HYDICE-urban.mat",
    "Salians_syn.mat",
    "Salians_syn_gt.mat",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_mat(path: Path) -> dict:
    try:
        mat = loadmat(str(path))
        keys = {}
        for k, v in mat.items():
            if not k.startswith("__") and hasattr(v, "shape"):
                keys[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
        return keys
    except Exception as exc:
        return {"error": str(exc)}


def download_all(fast_only: bool = False) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if CHECKSUM_FILE.exists():
        with open(CHECKSUM_FILE, "r", encoding="utf-8") as f:
            existing = json.load(f)

    targets = FAST_SUBSET if fast_only else list(DATASETS.keys())
    records = dict(existing)

    for fname in targets:
        meta = DATASETS[fname]
        dest = RAW_DIR / fname
        if dest.exists() and fname in existing:
            digest = sha256_file(dest)
            if digest == existing[fname]["sha256"]:
                print(f"[OK] {fname} (cached, sha256={digest[:12]}...)")
                continue

        print(f"[DL] Fetching {fname} from {meta['url']} ...")
        resp = requests.get(meta["url"], timeout=60)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            f.write(resp.content)

        digest = sha256_file(dest)
        keys = inspect_mat(dest)
        records[fname] = {
            "group": meta["group"],
            "url": meta["url"],
            "original_url": meta["original_url"],
            "bytes": dest.stat().st_size,
            "sha256": digest,
            "mat_keys": keys,
        }
        print(f"     Saved {dest.stat().st_size} bytes | keys={list(keys.keys())}")

    with open(CHECKSUM_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"Checksums written to {CHECKSUM_FILE}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Download representative subset only")
    args = parser.parse_args()
    download_all(fast_only=args.fast)

