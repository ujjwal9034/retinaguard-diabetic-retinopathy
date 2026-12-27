"use client";

import { useId, useState } from "react";

interface ExplainabilityViewerProps {
  eyeLabel: string;
  previewUrl: string | null;
  alignedOriginalBase64?: string;
  bengrahamBase64?: string;
  heatmapBase64?: string;
  loading: boolean;
}

type ViewMode = "overlay" | "side-by-side" | "bengraham" | "original" | "heatmap";

export default function ExplainabilityViewer({
  eyeLabel,
  previewUrl,
  alignedOriginalBase64,
  bengrahamBase64,
  heatmapBase64,
  loading,
}: ExplainabilityViewerProps) {
  const [viewMode, setViewMode] = useState<ViewMode>("overlay");
  const [opacity, setOpacity] = useState<number>(65);
  const sliderId = useId();

  const baseOriginalSrc = alignedOriginalBase64 || previewUrl;

  if (!previewUrl && !heatmapBase64) {
    return null;
  }

  return (
    <div className="print-card bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-200">
            AI Heatmap View — {eyeLabel}
          </h3>
          <p className="text-xs text-slate-400">
            Highlights the exact eye regions that the AI focused on for its decision
          </p>
        </div>

        <div className="no-print flex flex-wrap gap-1.5 bg-slate-950 p-1 rounded-lg border border-slate-800">
          {(
            [
              { id: "overlay", label: "Interactive Overlay" },
              { id: "side-by-side", label: "Side-by-Side" },
              ...(bengrahamBase64 ? [{ id: "bengraham", label: "Lesion View" }] : []),
              { id: "original", label: "Original" },
              { id: "heatmap", label: "Heatmap" },
            ] as const
          ).map((mode) => (
            <button
              key={mode.id}
              type="button"
              onClick={() => setViewMode(mode.id as ViewMode)}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                viewMode === mode.id
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {mode.label}
            </button>
          ))}
        </div>
      </div>

      {viewMode === "overlay" && heatmapBase64 && baseOriginalSrc ? (
        <div className="space-y-4">
          <div className="relative mx-auto w-fit max-w-md rounded-xl overflow-hidden bg-black border border-slate-800">
            <img
              src={baseOriginalSrc}
              alt={`${eyeLabel} aligned fundus scan`}
              className="block max-h-96 w-auto object-contain"
            />
            <img
              src={heatmapBase64}
              alt={`${eyeLabel} Grad-CAM overlay`}
              className="absolute inset-0 w-full h-full object-contain transition-opacity duration-150"
              style={{ opacity: opacity / 100 }}
            />
          </div>

          <div className="no-print max-w-md mx-auto space-y-1.5">
            <div className="flex items-center justify-between text-xs text-slate-300">
              <label htmlFor={sliderId} className="font-medium">
                Heatmap Overlay Opacity
              </label>
              <span className="font-mono text-indigo-300">{opacity}%</span>
            </div>
            <input
              id={sliderId}
              type="range"
              min={0}
              max={100}
              step={1}
              value={opacity}
              aria-valuetext={`${opacity}% heatmap opacity`}
              onChange={(e) => setOpacity(Number(e.target.value))}
              className="w-full cursor-pointer"
            />
            <div className="flex justify-between text-[11px] text-slate-500">
              <span>0% (Original Scan)</span>
              <span>50% Blend</span>
              <span>100% (Full Heatmap)</span>
            </div>
          </div>
        </div>
      ) : viewMode === "bengraham" && bengrahamBase64 ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-2">
            <p className="text-xs font-medium text-slate-400">Original Eye Scan</p>
            {baseOriginalSrc && (
              <img
                src={baseOriginalSrc}
                alt={`${eyeLabel} original eye scan`}
                className="w-full h-72 object-contain rounded-lg bg-black"
              />
            )}
          </div>
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-2">
            <p className="text-xs font-medium text-slate-400">
              Ben Graham Lesion View (Lighting Normalized)
            </p>
            <img
              src={bengrahamBase64}
              alt={`${eyeLabel} Ben Graham lesion contrast scan`}
              className="w-full h-72 object-contain rounded-lg bg-black"
            />
          </div>
        </div>
      ) : viewMode === "side-by-side" || !heatmapBase64 ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-2">
            <p className="text-xs font-medium text-slate-400">Original Eye Scan</p>
            {previewUrl && (
              <img
                src={previewUrl}
                alt={`${eyeLabel} original eye scan`}
                className="w-full h-72 object-contain rounded-lg bg-black"
              />
            )}
          </div>

          <div className="bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-2">
            <p className="text-xs font-medium text-slate-400">AI Focus Heatmap</p>
            {heatmapBase64 ? (
              <img
                src={heatmapBase64}
                alt={`${eyeLabel} heatmap`}
                className="w-full h-72 object-contain rounded-lg bg-black"
              />
            ) : (
              <div className="w-full h-72 rounded-lg border border-dashed border-slate-800 flex items-center justify-center text-slate-500 text-xs px-4 text-center">
                {loading
                  ? "Checking scan and creating heatmap..."
                  : "Click 'Analyze' to view AI focus heatmap"}
              </div>
            )}
          </div>
        </div>
      ) : viewMode === "original" ? (
        <div className="mx-auto max-w-md bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-2">
          <p className="text-xs font-medium text-slate-400">Original Eye Scan</p>
          {previewUrl && (
            <img
              src={previewUrl}
              alt={`${eyeLabel} original eye scan`}
              className="w-full h-80 object-contain rounded-lg bg-black"
            />
          )}
        </div>
      ) : (
        <div className="mx-auto max-w-md bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-2">
          <p className="text-xs font-medium text-slate-400">AI Focus Heatmap</p>
          {heatmapBase64 && (
            <img
              src={heatmapBase64}
              alt={`${eyeLabel} Grad-CAM heatmap`}
              className="w-full h-80 object-contain rounded-lg bg-black"
            />
          )}
        </div>
      )}

      {heatmapBase64 && (
        <div className="flex items-center justify-center gap-3 pt-1 text-[11px] text-slate-400">
          <span>Normal Area</span>
          <div className="h-2 w-36 rounded-full bg-gradient-to-r from-emerald-400 via-amber-400 to-rose-600" />
          <span>High AI Focus (Problem Spot)</span>
        </div>
      )}
    </div>
  );
}
