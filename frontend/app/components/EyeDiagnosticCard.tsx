"use client";

import { useRef, useState } from "react";
import {
  EyeScanState,
  SEVERITY_META,
  TRIAGE_STYLES,
} from "../types/diagnosis";
import ExplainabilityViewer from "./ExplainabilityViewer";
import ProbabilityBreakdown from "./ProbabilityBreakdown";

interface SamplePreset {
  id: string;
  label: string;
  url: string;
  fileName: string;
  mimeType: string;
}

interface EyeDiagnosticCardProps {
  eyeLabel: string;
  scan: EyeScanState;
  onFileSelect: (file: File) => void;
  onAnalyze: () => void;
  onSelectPreset?: (preset: SamplePreset) => void;
  samplePresets?: SamplePreset[];
}

export default function EyeDiagnosticCard({
  eyeLabel,
  scan,
  onFileSelect,
  onAnalyze,
  onSelectPreset,
  samplePresets,
}: EyeDiagnosticCardProps) {
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    if (selected) {
      onFileSelect(selected);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped && dropped.type.startsWith("image/")) {
      onFileSelect(dropped);
    }
  };

  const result = scan.result;
  const severityMeta =
    result !== null
      ? SEVERITY_META[result.severity_level] ?? SEVERITY_META[0]
      : null;
  const triageStyle =
    result?.triage ? TRIAGE_STYLES[result.triage.level] : null;

  return (
    <section className="space-y-5">
      {/* Drag-and-Drop Upload Bar */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`no-print border-2 border-dashed rounded-xl p-5 space-y-4 transition ${
          isDragging
            ? "bg-indigo-950/30 border-indigo-400"
            : "bg-slate-900/80 border-slate-700/80 hover:border-slate-600"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">{eyeLabel}</h2>
            <p className="text-xs text-slate-400">
              Upload a retinal eye photo (JPG/PNG). Non-eye photos are automatically rejected.
            </p>
          </div>
          {onSelectPreset && samplePresets && samplePresets.length > 0 && (
            <select
              aria-label="Load sample eye scan"
              defaultValue=""
              onChange={(e) => {
                const picked = samplePresets.find((s) => s.id === e.target.value);
                if (picked) onSelectPreset(picked);
                e.target.value = "";
              }}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition cursor-pointer"
            >
              <option value="" disabled>
                Load Sample Scan...
              </option>
              {samplePresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="flex flex-col sm:flex-row items-center gap-3">
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            aria-label={`Upload retinal scan for ${eyeLabel}`}
            onChange={handleInputChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="w-full sm:flex-1 px-4 py-3 rounded-lg border border-slate-700 bg-slate-950/70 hover:bg-slate-950 text-left flex items-center justify-between gap-3 transition cursor-pointer"
          >
            <div className="min-w-0">
              <p className="text-xs font-medium text-slate-200 truncate">
                {scan.file
                  ? scan.file.name
                  : "Drop eye photo here or click to choose..."}
              </p>
              <p className="text-[11px] text-slate-400">
                {scan.file
                  ? `${(scan.file.size / 1024).toFixed(1)} KB • Ready to check`
                  : "JPG, JPEG, PNG formats (at least 100×100 px)"}
              </p>
            </div>
            <span className="shrink-0 px-2.5 py-1 rounded bg-slate-800 text-[11px] font-medium text-slate-300 border border-slate-700">
              Browse
            </span>
          </button>

          <button
            type="button"
            onClick={onAnalyze}
            disabled={!scan.file || scan.loading}
            className="w-full sm:w-auto px-5 py-3 rounded-lg text-sm font-medium bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-500 transition whitespace-nowrap"
          >
            {scan.loading ? "Checking Scan..." : `Check ${eyeLabel}`}
          </button>
        </div>
      </div>

      {scan.error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/40 text-rose-300 text-sm space-y-1">
          <p className="text-xs font-bold uppercase tracking-wider text-rose-400">
            Scan Check Error
          </p>
          <p className="text-xs">{scan.error}</p>
        </div>
      )}

      {/* Image Quality Banner */}
      {result?.image_quality && (
        <div
          className={`print-card rounded-xl border px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs ${
            result.image_quality.warnings.length > 0
              ? "bg-amber-500/10 border-amber-500/30 text-amber-200"
              : "bg-emerald-500/10 border-emerald-500/30 text-emerald-200"
          }`}
        >
          <div className="space-y-0.5">
            <p className="font-semibold">
              Photo Quality Check: {result.image_quality.status === "Optimal" ? "Good" : "Needs Better Photo"}
            </p>
            {result.image_quality.warnings.length > 0 ? (
              <p className="text-[11px] opacity-90">
                {result.image_quality.warnings.join(" ")}
              </p>
            ) : (
              <p className="text-[11px] opacity-90">
                Eye area, brightness, and focus are clear for checking.
              </p>
            )}
          </div>
          <div className="flex flex-wrap gap-2 text-[11px] shrink-0">
            <span className="px-2.5 py-0.5 rounded bg-slate-950/60 border border-slate-700/60 font-mono">
              {result.image_quality.resolution}
            </span>
            <span
              title={`Focus score: ${result.image_quality.blur_score}`}
              className="px-2.5 py-0.5 rounded bg-slate-950/60 border border-slate-700/60"
            >
              Focus:{" "}
              <strong>
                {result.image_quality.blur_score >= 120
                  ? "Clear"
                  : result.image_quality.blur_score >= 60
                  ? "Good"
                  : "Blurry"}
              </strong>
            </span>
            <span
              title={`Brightness score: ${result.image_quality.mean_brightness}`}
              className="px-2.5 py-0.5 rounded bg-slate-950/60 border border-slate-700/60"
            >
              Brightness:{" "}
              <strong>
                {result.image_quality.mean_brightness < 45
                  ? "Dark"
                  : result.image_quality.mean_brightness > 215
                  ? "Too Bright"
                  : "Good"}
              </strong>
            </span>
          </div>
        </div>
      )}

      {/* Triage Alert Banner */}
      {result?.triage && triageStyle && (
        <div
          className={`print-card rounded-xl border p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${triageStyle.container}`}
        >
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-bold tracking-wider border ${triageStyle.pill}`}
              >
                {triageStyle.label}
              </span>
              <h3 className="text-sm font-semibold">{result.triage.headline}</h3>
            </div>
            <p className="text-xs opacity-90">{result.triage.recommendation}</p>
          </div>
          {result.predictive_entropy !== undefined && (
            <div
              title={`Entropy score: ${result.predictive_entropy}`}
              className="text-left sm:text-right shrink-0"
            >
              <p className="text-[10px] uppercase tracking-wider opacity-75">
                AI Certainty
              </p>
              <p className="text-sm font-semibold">
                {result.predictive_entropy < 0.75
                  ? "Very Sure"
                  : result.predictive_entropy < 1.0
                  ? "Medium"
                  : "Doubtful — Doctor Check"}
              </p>
            </div>
          )}
        </div>
      )}

      {/* KPI Cards + 5-Stage Severity Stepper */}
      {result && severityMeta && (
        <div className="space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="print-card bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">
                Result ({eyeLabel})
              </p>
              <div className="flex items-center gap-2.5 flex-wrap">
                <span
                  className={`px-3 py-1 rounded-full text-sm font-semibold border ${severityMeta.badge}`}
                >
                  {result.predictions}
                </span>
                <span className="text-xs text-slate-400">
                  Stage {result.severity_level} / 4
                </span>
              </div>
              <p className="text-[11px] text-slate-400">{severityMeta.clinicalNote}</p>
            </div>

            {(() => {
              const probs = result.class_probabilities ?? [];
              const topItem = probs.reduce(
                (best, cur) => (cur.mean_confidence > best.mean_confidence ? cur : best),
                probs[0] ?? { severity_level: result.severity_level, mean_confidence: result.confidence_score }
              );
              const cumPct =
                result.cumulative_stage_confidence ??
                probs
                  .filter((p) => p.severity_level >= result.severity_level)
                  .reduce((acc, p) => acc + p.mean_confidence, 0);
              const isSplit =
                Boolean(result.escalated_from_split) ||
                (result.severity_level > 0 && topItem.severity_level < result.severity_level);
              return (
                <div className="print-card bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-1">
                  <p className="text-[11px] uppercase tracking-wider text-slate-400">
                    {isSplit ? `Stage ${result.severity_level}+ Combined Risk` : "Model Confidence"}
                  </p>
                  <p className="text-2xl font-bold text-slate-100">
                    {isSplit ? `${Math.min(100, cumPct).toFixed(1)}%` : `${result.confidence_score}%`}
                  </p>
                  <p className="text-[11px] text-slate-400">
                    {isSplit
                      ? `Split across nearby stages (exact Stage ${result.severity_level}: ${result.confidence_score}%)`
                      : `4-view deterministic TTA + ${result.telemetry?.mc_passes ?? 30}-pass check`}
                  </p>
                </div>
              );
            })()}

            <div className="print-card bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-1">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">
                Prediction Doubt (±)
              </p>
              <p className="text-2xl font-bold text-slate-100">
                ±{result.clinical_uncertainty}%
              </p>
              <p className="text-[11px] text-slate-400">
                {result.clinical_uncertainty >= 5.0 ||
                (result.predictive_entropy ?? 0) >= 1.0
                  ? "Mixed stage probabilities — doctor should double check"
                  : "Stable result across repeated checks"}
              </p>
            </div>
          </div>

          {/* 5-Stage Severity Stepper */}
          <div className="print-card bg-slate-900 border border-slate-800 rounded-xl px-4 py-3 space-y-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-semibold text-slate-300">
                5-Stage Diabetic Retinopathy Scale
              </span>
              <span className="text-slate-400">
                Doctor Visit Advised: Stage 2 (Moderate) or higher
              </span>
            </div>
            <div className="grid grid-cols-5 gap-1.5">
              {[
                { lv: 0, name: "0 • No DR" },
                { lv: 1, name: "1 • Mild" },
                { lv: 2, name: "2 • Moderate" },
                { lv: 3, name: "3 • Severe" },
                { lv: 4, name: "4 • PDR" },
              ].map((st) => {
                const active = result.severity_level === st.lv;
                const stMeta = SEVERITY_META[st.lv] ?? SEVERITY_META[0];
                return (
                  <div
                    key={st.lv}
                    className={`rounded-lg px-2 py-1.5 text-center text-[11px] font-medium border transition ${
                      active
                        ? `${stMeta.badge} font-bold ring-2 ring-indigo-500/40`
                        : "bg-slate-950/50 border-slate-800 text-slate-400 opacity-65"
                    }`}
                  >
                    {st.name}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* 5-Class Breakdown */}
      {result?.class_probabilities && (
        <ProbabilityBreakdown
          probabilities={result.class_probabilities}
          predictedSeverity={result.severity_level}
        />
      )}

      {/* Explainability Viewer */}
      <ExplainabilityViewer
        eyeLabel={eyeLabel}
        previewUrl={scan.previewUrl}
        alignedOriginalBase64={result?.original_resized_base64}
        bengrahamBase64={result?.bengraham_base64}
        heatmapBase64={result?.heatmap_base64}
        loading={scan.loading}
      />
    </section>
  );
}
