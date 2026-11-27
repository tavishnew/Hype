import fs from "node:fs";
import path from "node:path";

const siteDir = path.resolve(import.meta.dirname, "..");
const repoResults = path.resolve(siteDir, "..", "results");
const publicResults = path.resolve(siteDir, "public", "results");
const srcData = path.resolve(siteDir, "src", "data");

if (!fs.existsSync(path.join(repoResults, "metrics.json"))) {
  console.error("ERROR: ../results/metrics.json does not exist. Run the notebook first.");
  process.exit(1);
}

fs.mkdirSync(publicResults, { recursive: true });
fs.mkdirSync(path.join(publicResults, "figures"), { recursive: true });
fs.mkdirSync(path.join(publicResults, "steps"), { recursive: true });
fs.mkdirSync(srcData, { recursive: true });

// Copy metrics.json strictly from ../results/
fs.copyFileSync(path.join(repoResults, "metrics.json"), path.join(srcData, "metrics.json"));
fs.copyFileSync(path.join(repoResults, "metrics.json"), path.join(publicResults, "metrics.json"));

// Copy generated figures and per-step PNGs
for (const sub of ["figures", "steps"]) {
  const srcSub = path.join(repoResults, sub);
  const dstSub = path.join(publicResults, sub);
  if (fs.existsSync(srcSub)) {
    for (const f of fs.readdirSync(srcSub)) {
      if (f.endsWith(".png") || f.endsWith(".csv")) {
        fs.copyFileSync(path.join(srcSub, f), path.join(dstSub, f));
      }
    }
  }
}

// Copy executed notebook & README summary if desired for download links
const nbSrc = path.resolve(siteDir, "..", "notebooks", "ebt_hyperspectral_proof.ipynb");
if (fs.existsSync(nbSrc)) {
  fs.copyFileSync(nbSrc, path.join(publicResults, "ebt_hyperspectral_proof.ipynb"));
}

console.log("Synced real notebook outputs from ../results/ into site/public/results & site/src/data.");

