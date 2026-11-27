"use client";

import React, { useState } from "react";

interface PipelineProps {
  meanIters: number;
  meanRuntime: number;
  fracPassedPct: number;
  stage2Time: number;
  paramsCount: number;
  gflops: number;
}

export default function PipelineDiagram({
  meanIters,
  meanRuntime,
  fracPassedPct,
  stage2Time,
  paramsCount,
  gflops,
}: PipelineProps) {
  const [activeStage, setActiveStage] = useState<"stage1" | "stage2" | "output">("stage1");

  const stageInfo = {
    stage1: {
      title: "Stage 1: LRSR via ADMM",
      detail: `We factor X_mat (B x HW) into low-rank background L and sparse anomaly residuals S. ADMM converges in ${meanIters.toFixed(1)} mean iterations (${meanRuntime.toFixed(2)}s per scene) and sends ${fracPassedPct.toFixed(1)}% of pixels as candidate mask A0 to Stage 2.`,
      equation: "min ||L||_* + lambda ||S||_{2,1}  s.t.  X = L + S",
    },
    stage2: {
      title: "Stage 2: Energy-Based Transformer",
      detail: `We score candidate pixels with an 8-token spectral transformer (${paramsCount.toLocaleString()} params, ${gflops.toFixed(2)} GFLOPs) and a spatial encoder over S. Projected gradient descent minimizes E in ${stage2Time.toFixed(2)}s on CPU.`,
      equation: "E(X, S, A) = E_spectral + E_spatial + E_prior",
    },
    output: {
      title: "Verified Map and Uncertainty",
      detail: "Refinement stops early when |dE| drops below 1e-4. Diagonal Hessian finite differences around the minimum give per-pixel spatial uncertainty alongside final anomaly probabilities.",
      equation: "A_{t+1} = Proj_[0,1](A_t - alpha_t grad_A E + sigma_t eps)",
    },
  };

  return (
    <div className="space-y-6 reveal-item">
      <div className="bg-[var(--bg)] p-4 sm:p-6">
        <svg
          viewBox="0 0 820 200"
          className="w-full h-auto"
          role="img"
          aria-label="Two-stage pipeline schematic from Hyperspectral Cube through Stage 1 LRSR-ADMM to Stage 2 EBT refinement"
        >
          <line x1="155" y1="95" x2="225" y2="95" stroke="var(--muted)" strokeWidth="2" />
          <polygon points="225,90 235,95 225,100" fill="var(--muted)" />

          <line x1="425" y1="95" x2="495" y2="95" stroke="var(--accent)" strokeWidth="2.5" />
          <polygon points="495,90 505,95 495,100" fill="var(--accent)" />

          <line x1="695" y1="95" x2="730" y2="95" stroke="var(--muted)" strokeWidth="2" />
          <polygon points="730,90 740,95 730,100" fill="var(--muted)" />

          <g>
            <rect x="15" y="45" width="140" height="100" fill="var(--surface)" />
            <text x="85" y="82" textAnchor="middle" fill="var(--ink)" fontSize="15" fontWeight="600">
              HSI Cube X
            </text>
            <text x="85" y="106" textAnchor="middle" fill="var(--muted)" fontSize="13">
              B x H x W bands
            </text>
            <text x="85" y="126" textAnchor="middle" fill="var(--muted)" fontSize="13">
              100% pixels
            </text>
          </g>

          <g
            onClick={() => setActiveStage("stage1")}
            className="cursor-pointer"
            role="button"
            tabIndex={0}
            aria-label="Inspect Stage 1 LRSR-ADMM details"
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                setActiveStage("stage1");
              }
            }}
          >
            <rect
              x="235"
              y="32"
              width="190"
              height="126"
              fill={activeStage === "stage1" ? "var(--surface)" : "var(--bg)"}
              stroke={activeStage === "stage1" ? "var(--accent)" : "var(--muted)"}
              strokeWidth={activeStage === "stage1" ? "2.5" : "1"}
            />
            <text x="330" y="66" textAnchor="middle" fill="var(--ink)" fontSize="16" fontWeight="700">
              Stage 1: LRSR
            </text>
            <text x="330" y="90" textAnchor="middle" fill="var(--muted)" fontSize="13">
              ADMM (SVT + L2,1)
            </text>
            <text x="330" y="114" textAnchor="middle" fill="var(--accent)" fontSize="14" fontWeight="600">
              {meanIters.toFixed(0)} iters · {meanRuntime.toFixed(2)}s
            </text>
            <text x="330" y="138" textAnchor="middle" fill="var(--muted)" fontSize="13">
              Passes {fracPassedPct.toFixed(0)}% pixels
            </text>
          </g>

          <text x="460" y="76" textAnchor="middle" fill="var(--accent)" fontSize="13" fontWeight="600">
            A0 ({fracPassedPct.toFixed(0)}%)
          </text>

          <g
            onClick={() => setActiveStage("stage2")}
            className="cursor-pointer"
            role="button"
            tabIndex={0}
            aria-label="Inspect Stage 2 EBT details"
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                setActiveStage("stage2");
              }
            }}
          >
            <rect
              x="505"
              y="32"
              width="190"
              height="126"
              fill={activeStage === "stage2" ? "var(--surface)" : "var(--bg)"}
              stroke={activeStage === "stage2" ? "var(--accent)" : "var(--muted)"}
              strokeWidth={activeStage === "stage2" ? "2.5" : "1"}
            />
            <text x="600" y="66" textAnchor="middle" fill="var(--ink)" fontSize="16" fontWeight="700">
              Stage 2: EBT
            </text>
            <text x="600" y="90" textAnchor="middle" fill="var(--muted)" fontSize="13">
              8-token Transformer
            </text>
            <text x="600" y="114" textAnchor="middle" fill="var(--accent)" fontSize="14" fontWeight="600">
              T &lt;= 10 steps · {stage2Time.toFixed(2)}s
            </text>
            <text x="600" y="138" textAnchor="middle" fill="var(--muted)" fontSize="13">
              {paramsCount.toLocaleString()} params
            </text>
          </g>

          <g
            onClick={() => setActiveStage("output")}
            className="cursor-pointer"
            role="button"
            tabIndex={0}
            aria-label="Inspect final map and uncertainty details"
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                setActiveStage("output");
              }
            }}
          >
            <rect
              x="740"
              y="45"
              width="70"
              height="100"
              fill={activeStage === "output" ? "var(--surface)" : "var(--bg)"}
              stroke={activeStage === "output" ? "var(--accent)" : "var(--muted)"}
              strokeWidth={activeStage === "output" ? "2.5" : "1"}
            />
            <text x="775" y="88" textAnchor="middle" fill="var(--ink)" fontSize="15" fontWeight="700">
              A_T
            </text>
            <text x="775" y="114" textAnchor="middle" fill="var(--muted)" fontSize="13">
              + Unc.
            </text>
          </g>

          <text x="15" y="186" fill="var(--muted)" fontSize="13">
            Select a stage block to inspect equations and measured cost.
          </text>
        </svg>
      </div>

      <div className="pl-5 py-1 flex flex-col md:flex-row md:items-center justify-between gap-4 bg-[var(--bg)] p-5">
        <div className="max-w-2xl">
          <div className="flex flex-wrap gap-2 mb-3">
            {(["stage1", "stage2", "output"] as const).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setActiveStage(k)}
                className={`px-3.5 py-1.5 text-sm font-medium transition-transform active:scale-95 ${
                  activeStage === k
                    ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                    : "bg-[var(--surface)] text-[var(--ink)] hover:opacity-80"
                }`}
              >
                {k === "stage1" ? "Stage 1: LRSR" : k === "stage2" ? "Stage 2: EBT" : "Map & Uncertainty"}
              </button>
            ))}
          </div>
          <h3 className="text-lg font-semibold text-[var(--ink)]">{stageInfo[activeStage].title}</h3>
          <p className="text-base text-[var(--muted)] mt-1">{stageInfo[activeStage].detail}</p>
        </div>
        <div className="bg-[var(--surface)] px-4 py-3 text-sm tabular shrink-0">
          {stageInfo[activeStage].equation}
        </div>
      </div>
    </div>
  );
}
