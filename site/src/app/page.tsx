import React from "react";
import metrics from "@/data/metrics.json";
import PipelineDiagram from "@/components/PipelineDiagram";
import RefinementScrubber from "@/components/RefinementScrubber";
import ScrollRevealWatcher from "@/components/ScrollRevealWatcher";
import { AblationChart, TransferAndFusionCharts } from "@/components/DataCharts";

export default function HomePage() {
  const hypeSummary = metrics.evaluation.summary.find((m) => m.method === "HYPE (LRSR+EBT)")!;
  const aeSummary = metrics.evaluation.summary.find((m) => m.method === "Autoencoder")!;
  const lrsrSummary = metrics.evaluation.summary.find((m) => m.method === "LRSR-only")!;
  const localRxSummary = metrics.evaluation.summary.find((m) => m.method === "Local RX")!;

  const stage2OnlyAvgTime = Number((hypeSummary.runtime_sec - lrsrSummary.runtime_sec).toFixed(2));
  const bestValEpoch = metrics.ebt_training.best_epoch;
  const valPosEnd = metrics.ebt_training.history.val_e_pos[bestValEpoch - 1];
  const valNegEnd = metrics.ebt_training.history.val_e_neg[bestValEpoch - 1];

  const hydiceHype = metrics.evaluation.per_dataset.find(
    (d) => d.scene === "HYDICE-urban" && d.method === "HYPE (LRSR+EBT)"
  )!;
  const hydiceAe = metrics.evaluation.per_dataset.find(
    (d) => d.scene === "HYDICE-urban" && d.method === "Autoencoder"
  )!;
  const urbanHype = metrics.evaluation.per_dataset.find(
    (d) => d.scene === "abu-urban-1" && d.method === "HYPE (LRSR+EBT)"
  )!;

  return (
    <div className="min-h-screen">
      <ScrollRevealWatcher />

      {/* Quiet single-row header across all viewports */}
      <header className="max-w-6xl mx-auto px-5 sm:px-8 pt-5 pb-3 flex items-center justify-between gap-4">
        <span className="text-sm sm:text-base font-semibold tracking-tight text-[var(--ink)]">
          HYPE Proof
        </span>
        <nav aria-label="Section navigation" className="flex items-center gap-4 sm:gap-6 text-sm text-[var(--muted)]">
          <a href="#pipeline" className="hover:text-[var(--ink)]">
            Pipeline
          </a>
          <a href="#scrubber" className="hover:text-[var(--ink)]">
            Scrubber
          </a>
          <a href="#results" className="hover:text-[var(--ink)]">
            Results
          </a>
          <a href="#team" className="hidden sm:inline hover:text-[var(--ink)]">
            Team
          </a>
        </nav>
      </header>

      <main>
        {/* 1. HERO: Concrete problem in one image triplet + short 2-line poster headline */}
        <section className="max-w-6xl mx-auto px-5 sm:px-8 pt-6 pb-14 sm:py-16 grid grid-cols-1 lg:grid-cols-12 gap-8 sm:gap-12 items-center">
          <div className="lg:col-span-6 space-y-5">
            <h1 className="font-display text-[2.75rem] sm:text-[4rem] lg:text-[4.75rem] leading-[0.98] tracking-[-0.03em] font-normal text-[var(--ink)]">
              Verify hidden<br />anomalies.
            </h1>
            <p className="text-base sm:text-lg text-[var(--muted)] max-w-lg leading-relaxed">
              We detect small targets in hyperspectral satellite images by minimizing compatibility energy over Low-Rank Sparse candidates instead of reconstructing backgrounds ({hypeSummary.pr_auc.toFixed(3)} vs. {aeSummary.pr_auc.toFixed(3)} mean PR-AUC across {metrics.metadata.scenes_count} cubes).
            </p>
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <a
                href="#scrubber"
                className="px-5 py-3 text-base font-semibold bg-[var(--accent)] text-[var(--accent-ink)] transition-transform active:scale-95"
              >
                Inspect steps
              </a>
              <a
                href="#results"
                className="px-5 py-3 text-base font-medium bg-[var(--surface)] text-[var(--ink)] transition-transform active:scale-95"
              >
                Measured data
              </a>
            </div>
          </div>

          <div className="lg:col-span-6 space-y-2.5">
            <div className="grid grid-cols-3 gap-2.5 shutter-reveal">
              <figure className="space-y-1">
                <div className="bg-[var(--surface)] aspect-square overflow-hidden">
                  <img
                    src={`/results/${metrics.hero_scene.rgb_png}`}
                    alt="Hyperspectral composite of ABU Airport scene 1 showing runway background"
                    width={256}
                    height={256}
                    className="w-full h-full object-cover"
                  />
                </div>
                <figcaption className="text-sm text-[var(--muted)]">
                  Scene
                </figcaption>
              </figure>
              <figure className="space-y-1">
                <div className="bg-[var(--surface)] aspect-square overflow-hidden">
                  <img
                    src={`/results/${metrics.hero_scene.gt_png}`}
                    alt="Ground truth mask showing 144 hidden aircraft anomaly pixels in ABU Airport scene 1"
                    width={256}
                    height={256}
                    className="w-full h-full object-cover"
                  />
                </div>
                <figcaption className="text-sm text-[var(--muted)]">
                  Targets ({metrics.hero_scene.gt_pixels} px)
                </figcaption>
              </figure>
              <figure className="space-y-1">
                <div className="bg-[var(--surface)] aspect-square overflow-hidden">
                  <img
                    src={`/results/${metrics.hero_scene.ebt_png}`}
                    alt="Stage 2 EBT anomaly map after projected Langevin energy minimization"
                    width={256}
                    height={256}
                    className="w-full h-full object-cover"
                  />
                </div>
                <figcaption className="text-sm text-[var(--accent)] font-semibold">
                  Detection
                </figcaption>
              </figure>
            </div>
            <p className="text-sm text-[var(--muted)] tabular">
              {metrics.hero_scene.name} ({metrics.hero_scene.shape.join("x")} {metrics.hero_scene.sensor}). Test PR-AUC: {metrics.hero_scene.test_pr_auc.toFixed(4)}.
            </p>
          </div>
        </section>

        {/* 2. WHY GENERATING NORMAL FAILS */}
        <section className="bg-[var(--surface)] py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 grid grid-cols-1 lg:grid-cols-12 gap-8 sm:gap-12 items-start">
            <div className="lg:col-span-5 space-y-4 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                Why generation fails
              </h2>
              <p className="text-base text-[var(--ink)]">
                Autoencoders learn to reconstruct normal spectra and flag high errors. When anomalies share continuum trends with background clutter, reconstruction generalizes over the anomaly or misfires on rare terrain.
              </p>
              <p className="text-base text-[var(--muted)] tabular">
                On held-out spatial splits, the 21,840-parameter autoencoder reaches {aeSummary.pr_auc.toFixed(3)} mean PR-AUC and drops to {hydiceAe.pr_auc.toFixed(4)} on HYDICE Urban, where HYPE reaches {hydiceHype.pr_auc.toFixed(4)}.
              </p>
            </div>
            <div className="lg:col-span-7 reveal-item">
              <figure className="space-y-2">
                <div className="bg-[var(--bg)] p-2">
                  <img
                    src="/results/figures/sec2_data_overview.png"
                    alt="Six hyperspectral scenes with RGB composites, ground-truth anomaly masks, and background versus anomaly mean spectra"
                    width={1200}
                    height={900}
                    loading="lazy"
                    className="w-full h-auto"
                  />
                </div>
                <figcaption className="text-sm text-[var(--muted)]">
                  Evaluation cubes across ABU, HYDICE Urban, San Diego, and synthetic-target Salinas (0.17% to 2.02% anomaly pixels).
                </figcaption>
              </figure>
            </div>
          </div>
        </section>

        {/* 3. THE IDEA: VERIFY, THEN REFINE */}
        <section className="py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 grid grid-cols-1 lg:grid-cols-12 gap-8 sm:gap-12 items-start">
            <div className="lg:col-span-6 space-y-4 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                Verify, then refine
              </h2>
              <p className="text-base text-[var(--ink)]">
                We score candidate anomaly maps with a learned scalar energy E(X, S, A) combining spectral prototype similarity, spatial sparse consistency, and smooth total-variation priors.
              </p>
              <p className="text-base text-[var(--muted)] tabular">
                Contrastive training pushes true maps below three negative families (random pixel flips, adversarial perturbations, shifted blobs). At validation epoch {bestValEpoch}, true map energy is {valPosEnd.toFixed(4)} vs. {valNegEnd.toFixed(4)} for negatives.
              </p>
            </div>
            <div className="lg:col-span-6 reveal-item">
              <figure className="space-y-2">
                <div className="bg-[var(--surface)] p-2">
                  <img
                    src="/results/figures/sec5_ebt_training.png"
                    alt="Contrastive training loss and validation positive versus negative energy separation curves across 24 epochs"
                    width={1100}
                    height={380}
                    loading="lazy"
                    className="w-full h-auto"
                  />
                </div>
                <figcaption className="text-sm text-[var(--muted)] tabular">
                  Contrastive loss and energy gap tracked strictly on validation blocks ({metrics.ebt_training.train_time_sec.toFixed(1)}s on CPU).
                </figcaption>
              </figure>
            </div>
          </div>
        </section>

        {/* 4. PIPELINE */}
        <section id="pipeline" className="bg-[var(--surface)] py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 space-y-8">
            <div className="max-w-2xl space-y-3 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                Two stages, one energy
              </h2>
              <p className="text-base text-[var(--muted)] tabular">
                Stage 1 runs fast ADMM across all spectra, passing {(metrics.lrsr_stage1.mean_fraction_passed * 100).toFixed(1)}% of candidate pixels to Stage 2 transformer verification.
              </p>
            </div>

            <PipelineDiagram
              meanIters={metrics.lrsr_stage1.mean_iterations}
              meanRuntime={metrics.lrsr_stage1.mean_runtime_sec}
              fracPassedPct={metrics.lrsr_stage1.mean_fraction_passed * 100}
              stage2Time={Math.max(0.05, stage2OnlyAvgTime)}
              paramsCount={metrics.ebt_training.params}
              gflops={metrics.ebt_training.gflops}
            />

            <figure className="space-y-2 reveal-item">
              <div className="bg-[var(--bg)] p-2">
                <img
                  src="/results/figures/sec4_lrsr_admm.png"
                  alt="Stage 1 ADMM low-rank background, sparse residual map, binary mask A0, and primal-dual convergence curve"
                  width={1600}
                  height={330}
                  loading="lazy"
                  className="w-full h-auto"
                />
              </div>
              <figcaption className="text-sm text-[var(--muted)] tabular">
                Stage 1 LRSR-ADMM on {metrics.hero_scene.name}: 11 iterations drop primal residual below 1e-3 and prune 84.0% of background pixels.
              </figcaption>
            </figure>
          </div>
        </section>

        {/* 5. INTERACTIVE SCRUBBER (CENTREPIECE) */}
        <section id="scrubber" className="py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 space-y-8">
            <div className="max-w-2xl space-y-3 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                Scrub the energy descent
              </h2>
              <p className="text-base text-[var(--muted)] tabular">
                Step through projected Langevin inference on {metrics.inference_steps.scene_name}. Energy drops from {metrics.inference_steps.steps[0].energy.toFixed(5)} to {metrics.inference_steps.steps[metrics.inference_steps.steps.length - 1].energy.toFixed(5)} before early stopping at step {metrics.inference_steps.steps_taken}.
              </p>
            </div>

            <RefinementScrubber
              sceneName={metrics.inference_steps.scene_name}
              steps={metrics.inference_steps.steps}
              earlyStopped={metrics.inference_steps.early_stopped}
              stepsTaken={metrics.inference_steps.steps_taken}
              rgbPath={metrics.hero_scene.rgb_png}
              gtPath={metrics.hero_scene.gt_png}
              uncertaintyPath={metrics.hero_scene.uncertainty_png}
            />
          </div>
        </section>

        {/* 6. RESULTS: MEASURED VS BASELINES & CLAIMS */}
        <section id="results" className="bg-[var(--surface)] py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 space-y-10">
            <div className="max-w-2xl space-y-3 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                Measured against baselines
              </h2>
              <p className="text-base text-[var(--muted)] tabular">
                Evaluated on identical unseen test blocks with validation-selected thresholds. Reported scores are verbatim averages without test peeking.
              </p>
            </div>

            {/* Responsive table (stacked on <640px so zero side-scroll clipping) */}
            <div className="bg-[var(--bg)] p-5 reveal-item">
              <table className="hidden md:table w-full text-sm text-left border-collapse tabular">
                <thead>
                  <tr className="border-b border-[var(--rule)] text-[var(--muted)]">
                    <th className="py-2.5 pr-4 font-medium">Method</th>
                    <th className="py-2.5 pr-4 font-medium">PR-AUC</th>
                    <th className="py-2.5 pr-4 font-medium">F1</th>
                    <th className="py-2.5 pr-4 font-medium">ROC-AUC</th>
                    <th className="py-2.5 pr-4 font-medium">ECE</th>
                    <th className="py-2.5 pr-4 font-medium">CPU Time</th>
                    <th className="py-2.5 font-medium">Params / GFLOPs</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.evaluation.summary.map((row) => {
                    const isHype = row.method.includes("HYPE");
                    return (
                      <tr
                        key={row.method}
                        className={`border-b border-[var(--rule)] ${isHype ? "font-semibold" : ""}`}
                      >
                        <td className={`py-3 pr-4 ${isHype ? "text-[var(--accent)]" : ""}`}>{row.method}</td>
                        <td className="py-3 pr-4">{row.pr_auc.toFixed(4)}</td>
                        <td className="py-3 pr-4">{row.f1.toFixed(4)}</td>
                        <td className="py-3 pr-4">{row.roc_auc.toFixed(4)}</td>
                        <td className="py-3 pr-4">{row.ece.toFixed(4)}</td>
                        <td className="py-3 pr-4">{row.runtime_sec.toFixed(2)}s</td>
                        <td className="py-3">
                          {row.params > 0 ? `${row.params.toLocaleString()} / ${row.gflops.toFixed(2)}` : "0"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>

              <div className="md:hidden space-y-3 tabular">
                {metrics.evaluation.summary.map((row) => {
                  const isHype = row.method.includes("HYPE");
                  return (
                    <div key={row.method} className="bg-[var(--surface)] p-3.5 space-y-1">
                      <div className={`font-semibold ${isHype ? "text-[var(--accent)]" : ""}`}>{row.method}</div>
                      <div className="grid grid-cols-2 gap-x-4 text-sm text-[var(--muted)]">
                        <span>PR-AUC: <strong className="text-[var(--ink)]">{row.pr_auc.toFixed(4)}</strong></span>
                        <span>F1: <strong className="text-[var(--ink)]">{row.f1.toFixed(4)}</strong></span>
                        <span>ROC: {row.roc_auc.toFixed(4)}</span>
                        <span>Time: {row.runtime_sec.toFixed(2)}s</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start reveal-item">
              <div className="lg:col-span-5 space-y-3">
                <h3 className="text-xl font-semibold">Claimed vs. measured</h3>
                <p className="text-base text-[var(--muted)] tabular">
                  Scenes like {urbanHype.scene} ({urbanHype.pr_auc.toFixed(3)}) and {hydiceHype.scene} ({hydiceHype.pr_auc.toFixed(3)}) match paper levels, while overall PR-AUC ({hypeSummary.pr_auc.toFixed(3)}) trails LRSR-only ({lrsrSummary.pr_auc.toFixed(3)}) and Local RX ({localRxSummary.pr_auc.toFixed(3)}) due to hard beach/airport clutter.
                </p>
              </div>
              <div className="lg:col-span-7 bg-[var(--bg)] p-5">
                <table className="hidden sm:table w-full text-sm text-left border-collapse tabular">
                  <thead>
                    <tr className="border-b border-[var(--rule)] text-[var(--muted)]">
                      <th className="py-2 pr-3 font-medium">Claim</th>
                      <th className="py-2 pr-3 font-medium">Paper</th>
                      <th className="py-2 pr-3 font-medium">Measured</th>
                      <th className="py-2 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.claims_vs_measured.map((c) => (
                      <tr key={c.claim_id} className="border-b border-[var(--rule)]">
                        <td className="py-2.5 pr-3">{c.claim}</td>
                        <td className="py-2.5 pr-3 text-[var(--muted)]">{c.claimed}</td>
                        <td className="py-2.5 pr-3 font-semibold">{c.measured}</td>
                        <td className="py-2.5">
                          <span
                            className={`font-semibold ${
                              c.status === "supported" ? "text-[var(--ink)]" : "text-[var(--accent)]"
                            }`}
                          >
                            {c.status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="sm:hidden space-y-3 tabular">
                  {metrics.claims_vs_measured.map((c) => (
                    <div key={c.claim_id} className="bg-[var(--surface)] p-3.5 space-y-1">
                      <div className="font-medium text-sm">{c.claim}</div>
                      <div className="flex flex-wrap justify-between gap-2 text-sm text-[var(--muted)]">
                        <span>Paper: {c.claimed}</span>
                        <span>Measured: <strong className="text-[var(--ink)]">{c.measured}</strong></span>
                        <span className={`font-semibold ${c.status === "supported" ? "text-[var(--ink)]" : "text-[var(--accent)]"}`}>
                          {c.status}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 7. ABLATION */}
        <section id="ablations" className="py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 grid grid-cols-1 lg:grid-cols-12 gap-8 sm:gap-12 items-start">
            <div className="lg:col-span-5 space-y-4 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                What each term adds
              </h2>
              <p className="text-base text-[var(--ink)] tabular">
                Dropping Stage 1 LRSR reduces mean PR-AUC by 0.0145 (to 0.4949). Dropping E_spatial or E_prior reduces PR-AUC to 0.5014 and 0.5033.
              </p>
              <p className="text-base text-[var(--muted)] tabular">
                Setting Langevin noise to zero lifts mean PR-AUC by +0.0131 to 0.5224 (F1 0.4146), showing fixed 0.01 Gaussian perturbation blurs sub-pixel targets. Removing E_spectral also slightly increases mean PR-AUC (+0.0128).
              </p>
            </div>
            <div className="lg:col-span-7">
              <AblationChart rows={metrics.ablations} />
            </div>
          </div>
        </section>

        {/* 8. TRANSFER & FUSION (SIMULATED CLEARLY MARKED) */}
        <section id="transfer" className="bg-[var(--surface)] py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 space-y-8">
            <div className="max-w-2xl space-y-3 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                Transfer and fusion
              </h2>
              <p className="text-base text-[var(--muted)] tabular">
                Trained strictly on ABU scenes, EBT keeps {metrics.zero_shot_transfer.mean_ebt_retention_pct.toFixed(1)}% PR-AUC retention on unseen HYDICE and San Diego scenes vs. {metrics.zero_shot_transfer.mean_ae_retention_pct.toFixed(1)}% for the autoencoder. Thermal results below use SIMULATED TIR data.
              </p>
            </div>

            <TransferAndFusionCharts
              targets={metrics.zero_shot_transfer.targets}
              fusionRows={metrics.fusion.summary}
              scalingRows={metrics.scaling.rows}
            />
          </div>
        </section>

        {/* 9. LIMITATIONS */}
        <section id="limitations" className="py-8 sm:py-20">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 grid grid-cols-1 lg:grid-cols-12 gap-8 sm:gap-12 items-start">
            <div className="lg:col-span-6 space-y-4 reveal-item">
              <h2 className="font-display text-3xl sm:text-4xl font-normal leading-tight">
                Observed failure modes
              </h2>
              <ul className="space-y-3 text-base text-[var(--muted)] list-disc pl-5">
                {metrics.limitations.notes.map((n, idx) => (
                  <li key={idx} className="tabular">
                    {n}
                  </li>
                ))}
              </ul>
              <p className="text-sm text-[var(--muted)] tabular pt-1">
                Measured on {metrics.metadata.hardware_note} ({metrics.ebt_training.peak_mem_mb.toFixed(1)} MB peak RSS).
              </p>
            </div>
            <div className="lg:col-span-6 reveal-item">
              <figure className="space-y-2">
                <div className="bg-[var(--surface)] p-2">
                  <img
                    src="/results/figures/sec13_limitations.png"
                    alt="Hard failure case on abu-beach-2 showing ground truth compared to EBT false positives on coastal glint"
                    width={1300}
                    height={380}
                    loading="lazy"
                    className="w-full h-auto"
                  />
                </div>
                <figcaption className="text-sm text-[var(--muted)] tabular">
                  Worst test scene ({metrics.limitations.worst_scene}): coastal surf glint produces false positives and {metrics.limitations.worst_scene_pr_auc.toFixed(4)} PR-AUC.
                </figcaption>
              </figure>
            </div>
          </div>
        </section>

        {/* 10. TEAM, MENTOR, INSTITUTE & LINKS */}
        <footer id="team" className="bg-[var(--surface)] py-12 sm:py-16">
          <div className="max-w-6xl mx-auto px-5 sm:px-8 grid grid-cols-1 md:grid-cols-12 gap-8">
            <div className="md:col-span-7 space-y-3">
              <h2 className="font-display text-3xl font-normal">Team and artifacts</h2>
              <p className="text-base text-[var(--ink)]">
                Tavish, Abhay Anand Jha, and Utkarsh Jha. Mentored by Dr. Javed Ahmad, Department of ECE, Maharaja Agrasen Institute of Technology, Delhi.
              </p>
              <p className="text-sm text-[var(--muted)] tabular">
                Generated directly from executed notebook outputs in results/metrics.json (seed {metrics.metadata.seed}, PyTorch {metrics.metadata.torch_version}).
              </p>
            </div>
            <div className="md:col-span-5 space-y-3">
              <div className="text-sm font-semibold text-[var(--ink)]">Downloads and source data</div>
              <div className="flex flex-col gap-2 text-base">
                <a
                  href="/results/ebt_hyperspectral_proof.ipynb"
                  download
                  className="underline decoration-[var(--rule)] hover:decoration-[var(--accent)] text-[var(--ink)]"
                >
                  Executed Jupyter notebook (.ipynb)
                </a>
                <a
                  href="/results/metrics.json"
                  target="_blank"
                  rel="noreferrer"
                  className="underline decoration-[var(--rule)] hover:decoration-[var(--accent)] text-[var(--ink)]"
                >
                  Raw results/metrics.json
                </a>
                <a
                  href="#scrubber"
                  className="underline decoration-[var(--rule)] hover:decoration-[var(--accent)] text-[var(--muted)]"
                >
                  Back to refinement scrubber
                </a>
              </div>
            </div>
          </div>
        </footer>
      </main>
    </div>
  );
}
