"use client";

import React, { useEffect, useState } from "react";

export interface StepPoint {
  t: number;
  energy: number;
  e_spectral: number;
  e_spatial: number;
  e_prior: number;
  pr_auc: number;
  f1: number;
  png: string;
}

interface RefinementScrubberProps {
  sceneName: string;
  steps: StepPoint[];
  earlyStopped: boolean;
  stepsTaken: number;
  rgbPath: string;
  gtPath: string;
  uncertaintyPath: string;
}

export default function RefinementScrubber({
  sceneName,
  steps,
  earlyStopped,
  stepsTaken,
  rgbPath,
  gtPath,
  uncertaintyPath,
}: RefinementScrubberProps) {
  const [stepIdx, setStepIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [prefersReducedMotion, setPrefersReducedMotion] = useState<boolean>(false);
  const [referenceView, setReferenceView] = useState<"rgb" | "gt" | "uncertainty">("gt");

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setPrefersReducedMotion(mq.matches);
    const handler = (e: MediaQueryListEvent) => setPrefersReducedMotion(e.matches);
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, []);

  useEffect(() => {
    if (!playing || prefersReducedMotion) return;
    const timer = setInterval(() => {
      setStepIdx((prev) => (prev + 1 >= steps.length ? 0 : prev + 1));
    }, 650);
    return () => clearInterval(timer);
  }, [playing, prefersReducedMotion, steps.length]);

  const active = steps[stepIdx] || steps[0];

  const svgW = 520;
  const svgH = 220;
  const padL = 56;
  const padR = 20;
  const padT = 20;
  const padB = 36;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const allE = steps.map((s) => s.energy);
  const maxE = Math.max(...allE, 0.001) * 1.1;
  const minE = 0;

  const xFor = (i: number) => padL + (i / Math.max(1, steps.length - 1)) * plotW;
  const yFor = (val: number) => padT + plotH - ((val - minE) / (maxE - minE)) * plotH;

  const totalPoints = steps.map((s, i) => `${xFor(i).toFixed(1)},${yFor(s.energy).toFixed(1)}`).join(" ");
  const specPoints = steps.map((s, i) => `${xFor(i).toFixed(1)},${yFor(s.e_spectral).toFixed(1)}`).join(" ");
  const spatPoints = steps.map((s, i) => `${xFor(i).toFixed(1)},${yFor(s.e_spatial).toFixed(1)}`).join(" ");

  const refSrc =
    referenceView === "rgb"
      ? `/results/${rgbPath}`
      : referenceView === "gt"
      ? `/results/${gtPath}`
      : `/results/${uncertaintyPath}`;

  const refAlt =
    referenceView === "rgb"
      ? `${sceneName} hyperspectral false-color composite`
      : referenceView === "gt"
      ? `${sceneName} binary anomaly ground-truth mask`
      : `${sceneName} curvature uncertainty map at minimum`;

  return (
    <div className="bg-[var(--surface)] p-5 sm:p-8 space-y-6 reveal-item">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-2">
        <div>
          <div className="text-sm text-[var(--muted)] tabular">
            Scene: {sceneName} · Step {active.t} of {stepsTaken}
            {earlyStopped ? " (stopped early: |dE| < 1e-4)" : ""}
          </div>
          <div className="text-2xl sm:text-3xl font-medium mt-1 tabular">
            Total energy {active.energy.toFixed(5)}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setStepIdx((s) => Math.max(0, s - 1));
            }}
            disabled={stepIdx === 0}
            className="px-3.5 py-2 text-sm bg-[var(--bg)] text-[var(--ink)] disabled:opacity-40 transition-transform active:scale-95"
          >
            Previous step
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setStepIdx((s) => Math.min(steps.length - 1, s + 1));
            }}
            disabled={stepIdx === steps.length - 1}
            className="px-3.5 py-2 text-sm bg-[var(--bg)] text-[var(--ink)] disabled:opacity-40 transition-transform active:scale-95"
          >
            Next step
          </button>
          <button
            type="button"
            onClick={() => {
              if (prefersReducedMotion) {
                setStepIdx((s) => (s + 1 >= steps.length ? 0 : s + 1));
              } else {
                setPlaying((p) => !p);
              }
            }}
            className="px-4 py-2 text-sm font-medium bg-[var(--accent)] text-[var(--accent-ink)] transition-transform active:scale-95"
          >
            {prefersReducedMotion ? "Step forward" : playing ? "Pause" : "Animate steps"}
          </button>
        </div>
      </div>

      <div>
        <div className="flex flex-wrap justify-between gap-2 text-sm text-[var(--muted)] mb-2 tabular">
          <label htmlFor="ebt-step-slider">Refinement iteration t</label>
          <span>
            t = {active.t} / {steps.length - 1}
          </span>
        </div>
        <input
          id="ebt-step-slider"
          type="range"
          min={0}
          max={steps.length - 1}
          step={1}
          value={stepIdx}
          onChange={(e) => {
            setPlaying(false);
            setStepIdx(Number(e.target.value));
          }}
          className="step-slider"
        />
        <div className="flex justify-between text-sm text-[var(--muted)] mt-1.5 tabular">
          {steps.map((s) => (
            <button
              key={s.t}
              type="button"
              onClick={() => {
                setPlaying(false);
                setStepIdx(s.t);
              }}
              className={`px-1.5 py-0.5 ${
                stepIdx === s.t ? "text-[var(--accent)] font-bold underline" : "hover:text-[var(--ink)]"
              }`}
            >
              {s.t}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4 space-y-2">
          <div className="text-sm font-semibold text-[var(--ink)] tabular">
            Anomaly probability A_{active.t}
          </div>
          <div className="bg-[var(--bg)] aspect-square overflow-hidden">
            <img
              src={`/results/${active.png}`}
              alt={`EBT anomaly map at refinement iteration ${active.t} for ${sceneName}`}
              width={256}
              height={256}
              className="w-full h-full object-contain transition-opacity duration-200"
            />
          </div>
          <p className="text-sm text-[var(--muted)] tabular">
            Test PR-AUC: {active.pr_auc.toFixed(4)} · Test F1: {active.f1.toFixed(4)}
          </p>
        </div>

        <div className="lg:col-span-4 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-semibold text-[var(--ink)]">
              {referenceView === "gt"
                ? "Ground truth"
                : referenceView === "rgb"
                ? "HSI composite"
                : "Uncertainty map"}
            </span>
            <div className="flex gap-1.5">
              {(["gt", "rgb", "uncertainty"] as const).map((view) => (
                <button
                  key={view}
                  type="button"
                  onClick={() => setReferenceView(view)}
                  className={`px-2.5 py-0.5 text-sm transition-colors ${
                    referenceView === view
                      ? "bg-[var(--accent)] text-[var(--accent-ink)] font-semibold"
                      : "bg-[var(--bg)] text-[var(--muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {view === "gt" ? "GT" : view === "rgb" ? "RGB" : "Unc."}
                </button>
              ))}
            </div>
          </div>
          <div className="bg-[var(--bg)] aspect-square overflow-hidden">
            <img
              src={refSrc}
              alt={refAlt}
              width={256}
              height={256}
              className="w-full h-full object-contain"
            />
          </div>
          <p className="text-sm text-[var(--muted)]">
            {referenceView === "uncertainty"
              ? "Inverse diagonal Hessian curvature at converged minimum."
              : referenceView === "gt"
              ? "144 annotated anomaly pixels in ABU Airport scene 1."
              : "Three-band composite from native 205-band AVIRIS cube."}
          </p>
        </div>

        <div className="lg:col-span-4 space-y-2">
          <div className="text-sm font-semibold text-[var(--ink)]">Energy descent across steps</div>
          <div className="bg-[var(--bg)] p-3">
            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="w-full h-auto"
              role="img"
              aria-label="Energy curve showing total energy E, spectral term, and spatial term descending across refinement steps"
            >
              {[0, 0.5, 1].map((frac) => {
                const y = padT + plotH * (1 - frac);
                const val = (minE + frac * (maxE - minE)).toFixed(3);
                return (
                  <g key={frac}>
                    <line x1={padL} y1={y} x2={svgW - padR} y2={y} stroke="var(--rule)" strokeWidth="1" />
                    <text x={padL - 8} y={y + 4} textAnchor="end" fill="var(--muted)" fontSize="13" className="tabular">
                      {val}
                    </text>
                  </g>
                );
              })}

              {steps.map((s, i) => (
                <text
                  key={s.t}
                  x={xFor(i)}
                  y={svgH - 10}
                  textAnchor="middle"
                  fill={i === stepIdx ? "var(--accent)" : "var(--muted)"}
                  fontSize="13"
                  fontWeight={i === stepIdx ? "700" : "400"}
                  className="tabular"
                >
                  {s.t}
                </text>
              ))}

              <line
                x1={xFor(stepIdx)}
                y1={padT}
                x2={xFor(stepIdx)}
                y2={padT + plotH}
                stroke="var(--accent)"
                strokeWidth="1.5"
                strokeDasharray="4 4"
              />

              <polyline fill="none" stroke="var(--muted)" strokeWidth="1.5" strokeDasharray="3 3" points={specPoints} />
              <polyline fill="none" stroke="var(--ink)" strokeWidth="1.5" strokeOpacity="0.5" points={spatPoints} />
              <polyline fill="none" stroke="var(--accent)" strokeWidth="3" points={totalPoints} />

              {steps.map((s, i) => (
                <circle
                  key={s.t}
                  cx={xFor(i)}
                  cy={yFor(s.energy)}
                  r={i === stepIdx ? 6 : 3}
                  fill={i === stepIdx ? "var(--accent)" : "var(--bg)"}
                  stroke="var(--accent)"
                  strokeWidth="2"
                />
              ))}
            </svg>

            <div className="grid grid-cols-3 gap-2 pt-3 text-sm tabular">
              <div>
                <span className="text-[var(--muted)] block">E_spectral</span>
                <span className="font-semibold">{active.e_spectral.toFixed(4)}</span>
              </div>
              <div>
                <span className="text-[var(--muted)] block">E_spatial</span>
                <span className="font-semibold">{active.e_spatial.toFixed(4)}</span>
              </div>
              <div>
                <span className="text-[var(--muted)] block">E_prior</span>
                <span className="font-semibold">{active.e_prior.toFixed(4)}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
