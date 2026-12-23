"use client";

import { ClassProbability, SEVERITY_META } from "../types/diagnosis";

interface ProbabilityBreakdownProps {
  probabilities: ClassProbability[];
  predictedSeverity: number;
}

export default function ProbabilityBreakdown({
  probabilities,
  predictedSeverity,
}: ProbabilityBreakdownProps) {
  return (
    <div className="print-card bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-200">
            Stage-by-Stage Probability Breakdown
          </h3>
          <p className="text-xs text-slate-400">
            Confidence percentage for each of the 5 Diabetic Retinopathy stages
          </p>
        </div>
        <span className="text-[11px] font-mono px-2.5 py-1 rounded-md bg-slate-800 text-slate-300 border border-slate-700">
          5 DR Stages
        </span>
      </div>

      <div className="space-y-3">
        {probabilities.map((item) => {
          const meta = SEVERITY_META[item.severity_level] ?? SEVERITY_META[0];
          const isWinner = item.severity_level === predictedSeverity;
          const widthPct = Math.max(item.mean_confidence, item.mean_confidence > 0 ? 1.5 : 0);

          return (
            <div key={item.severity_level} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className={`font-medium ${
                      isWinner ? "text-white" : "text-slate-300"
                    }`}
                  >
                    Stage {item.severity_level}: {item.label}
                  </span>
                  {isWinner && (
                    <span className="px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/40">
                      Predicted
                    </span>
                  )}
                </div>
                <span className="font-mono text-slate-300">
                  {item.mean_confidence.toFixed(2)}%{" "}
                  <span className="text-slate-500">
                    (±{item.uncertainty.toFixed(2)}%)
                  </span>
                </span>
              </div>

              <div className="h-2.5 w-full rounded-full bg-slate-950 border border-slate-800 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${meta.bar} ${
                    isWinner ? "opacity-100" : "opacity-65"
                  }`}
                  style={{ width: `${widthPct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
