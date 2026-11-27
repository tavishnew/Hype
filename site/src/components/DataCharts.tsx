import React from "react";

interface AblationRow {
  variant: string;
  pr_auc: number;
  f1: number;
  roc_auc: number;
  runtime_sec: number;
  delta_pr_auc: number;
}

interface TransferTarget {
  target_scene: string;
  sensor: string;
  ebt_in_domain_pr: number;
  ebt_zeroshot_pr: number;
  ebt_retention_pct: number;
  ae_in_domain_pr: number;
  ae_zeroshot_pr: number;
  ae_retention_pct: number;
}

interface FusionRow {
  mode: string;
  is_simulated: boolean;
  pr_auc: number;
  f1: number;
  roc_auc: number;
  ece: number;
}

interface ScalingRow {
  grid: string;
  pixels: number;
  stage1_lrsr_sec: number;
  stage2_gated_sec: number;
  stage2_ungated_sec: number;
}

export function AblationChart({ rows }: { rows: AblationRow[] }) {
  const maxVal = Math.max(...rows.map((r) => r.pr_auc), 0.6);
  const rowH = 34;
  const h = rows.length * rowH + 20;
  const labelW = 190;
  const barMaxW = 310;

  return (
    <div className="bg-[var(--surface)] p-5 reveal-item">
      <svg
        viewBox={`0 0 650 ${h}`}
        className="w-full h-auto"
        role="img"
        aria-label="Horizontal bar chart comparing mean test PR-AUC across model ablations"
      >
        {rows.map((r, i) => {
          const y = 12 + i * rowH;
          const w = (r.pr_auc / maxVal) * barMaxW;
          const isFull = r.variant.includes("Full");
          return (
            <g key={r.variant}>
              <text
                x={labelW - 10}
                y={y + 16}
                textAnchor="end"
                fill="var(--ink)"
                fontSize="13"
                fontWeight={isFull ? "700" : "400"}
              >
                {r.variant}
              </text>
              <rect x={labelW} y={y + 4} width={barMaxW} height="16" fill="var(--bg)" />
              <rect
                x={labelW}
                y={y + 4}
                width={w}
                height="16"
                fill={isFull ? "var(--accent)" : "var(--muted)"}
              />
              <text
                x={labelW + barMaxW + 10}
                y={y + 16}
                fill="var(--ink)"
                fontSize="13"
                fontWeight={isFull ? "700" : "500"}
                className="tabular"
              >
                {r.pr_auc.toFixed(3)} ({r.delta_pr_auc >= 0 ? "+" : ""}
                {r.delta_pr_auc.toFixed(3)})
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function TransferAndFusionCharts({
  targets,
  fusionRows,
  scalingRows,
}: {
  targets: TransferTarget[];
  fusionRows: FusionRow[];
  scalingRows: ScalingRow[];
}) {
  const w = 540;
  const h = 230;
  const padL = 56;
  const padR = 24;
  const padT = 20;
  const padB = 38;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const maxPx = Math.max(...scalingRows.map((r) => r.pixels));
  const maxSec = Math.max(...scalingRows.map((r) => Math.max(r.stage1_lrsr_sec, r.stage2_ungated_sec))) * 1.1;

  const sx = (px: number) => padL + (px / maxPx) * pw;
  const sy = (sec: number) => padT + ph - (sec / maxSec) * ph;

  const lineS1 = scalingRows.map((r) => `${sx(r.pixels).toFixed(1)},${sy(r.stage1_lrsr_sec).toFixed(1)}`).join(" ");
  const lineS2G = scalingRows.map((r) => `${sx(r.pixels).toFixed(1)},${sy(r.stage2_gated_sec).toFixed(1)}`).join(" ");
  const lineS2U = scalingRows.map((r) => `${sx(r.pixels).toFixed(1)},${sy(r.stage2_ungated_sec).toFixed(1)}`).join(" ");

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        <div className="bg-[var(--bg)] p-5 sm:p-6 space-y-4 reveal-item">
          <h3 className="text-lg font-semibold">Zero-shot transfer (trained on ABU only)</h3>
          <p className="text-base text-[var(--muted)]">
            Both models train strictly on ABU scenes and transfer without fine-tuning to unseen sensors.
          </p>
          <table className="hidden sm:table w-full text-sm text-left border-collapse tabular">
            <thead>
              <tr className="border-b border-[var(--rule)] text-[var(--muted)]">
                <th className="py-2 pr-2 font-medium">Target</th>
                <th className="py-2 pr-2 font-medium">Transfer PR</th>
                <th className="py-2 pr-2 font-medium">EBT Ret.</th>
                <th className="py-2 font-medium">AE Ret.</th>
              </tr>
            </thead>
            <tbody>
              {targets.map((t) => (
                <tr key={t.target_scene} className="border-b border-[var(--rule)]">
                  <td className="py-2.5 pr-2 font-medium">{t.target_scene}</td>
                  <td className="py-2.5 pr-2">{t.ebt_zeroshot_pr.toFixed(3)}</td>
                  <td className="py-2.5 pr-2 font-semibold text-[var(--accent)]">
                    {t.ebt_retention_pct.toFixed(1)}%
                  </td>
                  <td className="py-2.5 text-[var(--muted)]">{t.ae_retention_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="sm:hidden space-y-3 tabular">
            {targets.map((t) => (
              <div key={t.target_scene} className="bg-[var(--surface)] p-3 space-y-1">
                <div className="font-semibold">{t.target_scene}</div>
                <div className="text-sm text-[var(--muted)]">
                  PR: {t.ebt_zeroshot_pr.toFixed(3)} · EBT: <strong className="text-[var(--accent)]">{t.ebt_retention_pct.toFixed(1)}%</strong> · AE: {t.ae_retention_pct.toFixed(1)}%
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-[var(--bg)] p-5 sm:p-6 space-y-4 reveal-item">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-lg font-semibold">Multimodal thermal fusion</h3>
            <span className="px-2.5 py-0.5 text-sm font-semibold bg-[var(--accent)] text-[var(--accent-ink)]">
              SIMULATED TIR
            </span>
          </div>
          <p className="text-base text-[var(--muted)]">
            Public datasets lack co-registered thermal bands. These thermal channels are synthesized from SWIR clutter and ground truth, marked SIMULATED here and in metrics.json.
          </p>
          <table className="hidden sm:table w-full text-sm text-left border-collapse tabular">
            <thead>
              <tr className="border-b border-[var(--rule)] text-[var(--muted)]">
                <th className="py-2 pr-2 font-medium">Modality</th>
                <th className="py-2 pr-2 font-medium">PR-AUC</th>
                <th className="py-2 pr-2 font-medium">F1</th>
                <th className="py-2 font-medium">ROC</th>
              </tr>
            </thead>
            <tbody>
              {fusionRows.map((f) => (
                <tr key={f.mode} className="border-b border-[var(--rule)]">
                  <td className="py-2.5 pr-2 font-medium">{f.mode}</td>
                  <td className="py-2.5 pr-2 font-semibold">{f.pr_auc.toFixed(3)}</td>
                  <td className="py-2.5 pr-2">{f.f1.toFixed(3)}</td>
                  <td className="py-2.5">{f.roc_auc.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="sm:hidden space-y-3 tabular">
            {fusionRows.map((f) => (
              <div key={f.mode} className="bg-[var(--surface)] p-3 space-y-1">
                <div className="font-semibold">{f.mode}</div>
                <div className="text-sm text-[var(--muted)]">
                  PR-AUC: <strong className="text-[var(--ink)]">{f.pr_auc.toFixed(3)}</strong> · F1: {f.f1.toFixed(3)} · ROC: {f.roc_auc.toFixed(3)}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="bg-[var(--bg)] p-6 space-y-3 reveal-item">
        <div className="flex flex-col sm:flex-row sm:items-baseline justify-between gap-2">
          <h3 className="text-lg font-semibold">Tiled scaling test (CPU runtime vs. pixel count)</h3>
          <span className="text-sm text-[var(--muted)]">
            Measured on abu-airport-1 tiles (50x50 to 250x250 px)
          </span>
        </div>
        <div>
          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-auto"
            role="img"
            aria-label="Line chart showing CPU scaling across pixel counts for Stage 1 ADMM, Stage 2 gated EBT, and Stage 2 ungated EBT"
          >
            {[0, 0.5, 1].map((fr) => {
              const yy = padT + ph * (1 - fr);
              return (
                <g key={fr}>
                  <line x1={padL} y1={yy} x2={w - padR} y2={yy} stroke="var(--rule)" strokeWidth="1" />
                  <text x={padL - 8} y={yy + 4} textAnchor="end" fill="var(--muted)" fontSize="13" className="tabular">
                    {(fr * maxSec).toFixed(1)}s
                  </text>
                </g>
              );
            })}

            {scalingRows.map((r) => (
              <text
                key={r.grid}
                x={sx(r.pixels)}
                y={h - 10}
                textAnchor="middle"
                fill="var(--muted)"
                fontSize="13"
                className="tabular"
              >
                {r.grid}
              </text>
            ))}

            <polyline fill="none" stroke="var(--muted)" strokeWidth="2" points={lineS1} />
            <polyline fill="none" stroke="var(--ink)" strokeWidth="2" strokeDasharray="5 4" points={lineS2U} />
            <polyline fill="none" stroke="var(--accent)" strokeWidth="3" points={lineS2G} />

            {scalingRows.map((r) => (
              <g key={r.grid}>
                <circle cx={sx(r.pixels)} cy={sy(r.stage1_lrsr_sec)} r="3.5" fill="var(--muted)" />
                <circle cx={sx(r.pixels)} cy={sy(r.stage2_ungated_sec)} r="3.5" fill="var(--ink)" />
                <circle cx={sx(r.pixels)} cy={sy(r.stage2_gated_sec)} r="4" fill="var(--accent)" />
              </g>
            ))}
          </svg>
        </div>
        <div className="flex flex-wrap gap-6 text-sm pt-2 tabular">
          <span className="text-[var(--muted)]">
            Grey: Stage 1 LRSR-ADMM (13.35s at 250x250)
          </span>
          <span className="text-[var(--ink)]">
            Dashed: Stage 2 EBT ungated (3.48s at 250x250)
          </span>
          <span className="text-[var(--accent)] font-semibold">
            Accent: Stage 2 EBT gated by A0 (1.60s at 250x250)
          </span>
        </div>
      </div>
    </div>
  );
}
