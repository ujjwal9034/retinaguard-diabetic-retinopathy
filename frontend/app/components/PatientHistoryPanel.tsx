"use client";

import { useMemo, useState } from "react";
import {
  PatientProfile,
  SEVERITY_META,
  StoredScreening,
} from "../types/diagnosis";

interface PatientHistoryPanelProps {
  patients: PatientProfile[];
  selectedPatientId: number | null;
  onSelectPatient: (id: number) => void;
  screenings: StoredScreening[];
  loading: boolean;
  onDeleteScreening: (id: number) => void;
  onUpdateReview: (
    id: number,
    reviewStatus: string,
    doctorNote: string,
    followUpDate: string
  ) => Promise<void>;
  onGoToWorkspace: () => void;
  activeFilter?: "ALL" | "URGENT" | "PENDING";
  onChangeFilter?: (f: "ALL" | "URGENT" | "PENDING") => void;
}

function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function PatientHistoryPanel({
  patients,
  selectedPatientId,
  onSelectPatient,
  screenings,
  loading,
  onDeleteScreening,
  onUpdateReview,
  onGoToWorkspace,
  activeFilter,
  onChangeFilter,
}: PatientHistoryPanelProps) {
  const [eyeFilter, setEyeFilter] = useState<string>("ALL");
  const [baselineId, setBaselineId] = useState<number | null>(null);
  const [followupId, setFollowupId] = useState<number | null>(null);
  const [editingReviewId, setEditingReviewId] = useState<number | null>(null);
  const [draftStatus, setDraftStatus] = useState<string>("Pending Review");
  const [draftNote, setDraftNote] = useState<string>("");
  const [draftFollowUp, setDraftFollowUp] = useState<string>("");
  const [savingReview, setSavingReview] = useState<boolean>(false);
  const [patientQuery, setPatientQuery] = useState<string>("");
  const [internalFilter, setInternalFilter] = useState<"ALL" | "URGENT" | "PENDING">("ALL");
  const patientFilter = activeFilter ?? internalFilter;
  const setPatientFilter = (f: "ALL" | "URGENT" | "PENDING") => {
    setInternalFilter(f);
    onChangeFilter?.(f);
  };

  const filteredPatients = useMemo(() => {
    const q = patientQuery.trim().toLowerCase();
    return patients.filter((p) => {
      if (patientFilter === "URGENT" && (p.latest_severity ?? -1) < 2) {
        return false;
      }
      if (
        patientFilter === "PENDING" &&
        p.latest_review_status !== "Pending Review"
      ) {
        return false;
      }
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.patient_code.toLowerCase().includes(q) ||
        String(p.latest_prediction || "").toLowerCase().includes(q)
      );
    });
  }, [patients, patientQuery, patientFilter]);

  const selectedPatient = useMemo(
    () => patients.find((p) => p.id === selectedPatientId) ?? null,
    [patients, selectedPatientId]
  );

  const filteredScreenings = useMemo(() => {
    if (eyeFilter === "ALL") return screenings;
    return screenings.filter((s) => s.eye_label === eyeFilter);
  }, [screenings, eyeFilter]);

  const effectiveBaseline = useMemo(() => {
    if (filteredScreenings.length === 0) return null;
    return (
      filteredScreenings.find((s) => s.id === baselineId) ??
      filteredScreenings[0]
    );
  }, [filteredScreenings, baselineId]);

  const effectiveFollowup = useMemo(() => {
    if (filteredScreenings.length === 0) return null;
    return (
      filteredScreenings.find((s) => s.id === followupId) ??
      filteredScreenings[filteredScreenings.length - 1]
    );
  }, [filteredScreenings, followupId]);

  const progressionSummary = useMemo(() => {
    if (filteredScreenings.length < 2 || !effectiveBaseline || !effectiveFollowup) {
      return null;
    }
    const stageDelta =
      effectiveFollowup.severity_level - effectiveBaseline.severity_level;
    const confidenceDelta = Number(
      (
        effectiveFollowup.confidence_score - effectiveBaseline.confidence_score
      ).toFixed(2)
    );

    if (stageDelta > 0) {
      return {
        tone: "bg-rose-500/10 border-rose-500/30 text-rose-200",
        pill: "bg-rose-500/20 text-rose-300 border-rose-500/40",
        badge: `PROGRESSED (+${stageDelta} STAGE)`,
        message: `Severity increased from Stage ${effectiveBaseline.severity_level} (${effectiveBaseline.predictions}) to Stage ${effectiveFollowup.severity_level} (${effectiveFollowup.predictions}). Recommend specialist review.`,
        confidenceDelta,
      };
    }
    if (stageDelta < 0) {
      return {
        tone: "bg-emerald-500/10 border-emerald-500/30 text-emerald-200",
        pill: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
        badge: `IMPROVED (${stageDelta} STAGE)`,
        message: `Severity decreased from Stage ${effectiveBaseline.severity_level} (${effectiveBaseline.predictions}) to Stage ${effectiveFollowup.severity_level} (${effectiveFollowup.predictions}).`,
        confidenceDelta,
      };
    }
    return {
      tone: "bg-sky-500/10 border-sky-500/30 text-sky-200",
      pill: "bg-sky-500/20 text-sky-300 border-sky-500/40",
      badge: "STABLE (NO STAGE CHANGE)",
      message: `Patient remained at Stage ${effectiveFollowup.severity_level} (${effectiveFollowup.predictions}) between compared visits (Confidence shift: ${confidenceDelta >= 0 ? "+" : ""}${confidenceDelta}%).`,
      confidenceDelta,
    };
  }, [filteredScreenings.length, effectiveBaseline, effectiveFollowup]);

  // SVG Trend Chart coordinates (responsive width + label thinning to prevent overlaps)
  const chartWidth = Math.max(640, filteredScreenings.length * 64 + 80);
  const labelStep = Math.max(1, Math.ceil(filteredScreenings.length / 8));

  const chartPoints = useMemo(() => {
    if (filteredScreenings.length === 0) return [];
    const height = 180;
    const padX = 52;
    const padY = 26;
    const usableW = chartWidth - padX * 2;
    const usableH = height - padY * 2 - 14;

    return filteredScreenings.map((item, idx) => {
      const x =
        filteredScreenings.length === 1
          ? chartWidth / 2
          : padX + (idx / (filteredScreenings.length - 1)) * usableW;
      const y = padY + ((4 - item.severity_level) / 4) * usableH;
      return { x, y, item, visitNum: idx + 1 };
    });
  }, [filteredScreenings, chartWidth]);

  return (
    <div className="space-y-6">
      {/* Patient Selector Strip */}
      <section className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">
              Patient Records &amp; Past Visits
            </h2>
            <p className="text-xs text-slate-400">
              Compare old vs. recent eye checkups saved in the local database
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Filter visits by eye"
              value={eyeFilter}
              onChange={(e) => {
                setEyeFilter(e.target.value);
                setBaselineId(null);
                setFollowupId(null);
              }}
              className="px-3 py-1.5 rounded-lg text-xs bg-slate-950 border border-slate-700 text-slate-200"
            >
              <option value="ALL">All Eyes / Modes</option>
              <option value="Single Scan">Single Scan</option>
              <option value="Right Eye (OD)">Right Eye (OD)</option>
              <option value="Left Eye (OS)">Left Eye (OS)</option>
            </select>

            <button
              type="button"
              onClick={onGoToWorkspace}
              className="px-3.5 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white transition"
            >
              + New Scan for Patient
            </button>
          </div>
        </div>

        {/* Doctor Search & Triage Filter Bar */}
        <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 pt-1">
          <input
            type="search"
            placeholder="Search patient by name, ID (PT-2026-...), or diagnosis..."
            value={patientQuery}
            onChange={(e) => setPatientQuery(e.target.value)}
            className="flex-1 px-3 py-2 rounded-lg text-xs bg-slate-950 border border-slate-700 text-slate-100"
          />
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                { id: "ALL", label: `All (${patients.length})` },
                { id: "URGENT", label: "High Risk (Stage 2+)" },
                { id: "PENDING", label: "Waiting Review" },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setPatientFilter(f.id)}
                className={`px-2.5 py-1.5 rounded-lg text-[11px] font-medium border transition ${
                  patientFilter === f.id
                    ? "bg-indigo-600 text-white border-indigo-500"
                    : "bg-slate-950 text-slate-300 border-slate-700 hover:border-slate-600"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {/* Patient Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {filteredPatients.map((p) => {
            const active = p.id === selectedPatientId;
            const meta =
              p.latest_severity !== null && p.latest_severity !== undefined
                ? SEVERITY_META[p.latest_severity] ?? SEVERITY_META[0]
                : null;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => {
                  onSelectPatient(p.id);
                  setBaselineId(null);
                  setFollowupId(null);
                }}
                className={`text-left rounded-xl p-4 border transition ${
                  active
                    ? "bg-indigo-950/40 border-indigo-500"
                    : "bg-slate-950 border-slate-800 hover:border-slate-700"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <p className="text-sm font-semibold text-slate-100">
                      {p.name}
                    </p>
                    <p className="text-xs font-mono text-indigo-300">
                      {p.patient_code}
                    </p>
                  </div>
                  <span className="px-2 py-0.5 rounded-md text-[11px] font-mono bg-slate-900 border border-slate-700 text-slate-300">
                    {p.total_scans ?? 0} scans
                  </span>
                </div>

                <div className="mt-3 flex items-center justify-between text-[11px] text-slate-400">
                  <span>
                    {p.age ? `${p.age}y` : "Age —"} •{" "}
                    {p.diabetes_years ? `${p.diabetes_years}y DM` : "DM —"}
                  </span>
                  {meta && p.latest_prediction ? (
                    <span
                      className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${meta.badge}`}
                    >
                      {p.latest_prediction}
                    </span>
                  ) : (
                    <span className="text-slate-500">No scans yet</span>
                  )}
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Selected Patient Empty / Loading State */}
      {loading ? (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-8 text-center text-sm text-slate-400">
          Loading patient screening history...
        </div>
      ) : filteredScreenings.length === 0 ? (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-8 text-center space-y-3">
          <p className="text-sm text-slate-300 font-medium">
            No saved scans yet for{" "}
            <span className="text-indigo-300">
              {selectedPatient?.name ?? "this patient"}
            </span>
            {eyeFilter !== "ALL" ? ` (${eyeFilter})` : ""}.
          </p>
          <p className="text-xs text-slate-400">
            Select this patient in the Scan &amp; Check tab and analyze 1 or 2 scans to track stage changes over time.
          </p>
          <button
            type="button"
            onClick={onGoToWorkspace}
            className="px-4 py-2 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition"
          >
            Go to Scan &amp; Check
          </button>
        </div>
      ) : (
        <>
          {/* Progression Alert */}
          {progressionSummary && (
            <section
              className={`rounded-xl border p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${progressionSummary.tone}`}
            >
              <div className="space-y-1">
                <span
                  className={`inline-block px-2 py-0.5 rounded text-[10px] font-bold tracking-wider border ${progressionSummary.pill}`}
                >
                  {progressionSummary.badge}
                </span>
                <p className="text-xs">{progressionSummary.message}</p>
              </div>
              <div className="text-left sm:text-right shrink-0">
                <p className="text-[10px] uppercase opacity-75">
                  Visits Analyzed
                </p>
                <p className="text-sm font-mono font-semibold">
                  {filteredScreenings.length} total
                </p>
              </div>
            </section>
          )}

          {/* Longitudinal Stage Trend SVG Chart */}
          <section className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-200">
                Severity Stage Timeline — {selectedPatient?.name} (
                {selectedPatient?.patient_code})
              </h3>
              <p className="text-xs text-slate-400">
                DR stage history across saved visits (0 = Healthy, 4 = Severe/Advanced)
              </p>
            </div>

            <div className="overflow-x-auto pb-1">
              <svg
                viewBox={`0 0 ${chartWidth} 190`}
                style={{ width: `${Math.min(100, 100)}%`, minWidth: `${Math.max(480, Math.min(chartWidth, 1200))}px` }}
                className="h-52 bg-slate-950 rounded-xl border border-slate-800"
                role="img"
                aria-label="DR severity progression chart across visits"
              >
                {[0, 1, 2, 3, 4].map((stage) => {
                  const y = 26 + ((4 - stage) / 4) * 114;
                  return (
                    <g key={stage}>
                      <line
                        x1="44"
                        y1={y}
                        x2={chartWidth - 24}
                        y2={y}
                        stroke="#1e293b"
                        strokeDasharray="3 3"
                      />
                      <text
                        x="12"
                        y={y + 4}
                        fill="#94a3b8"
                        fontSize="10"
                        fontFamily="monospace"
                      >
                        S{stage}
                      </text>
                    </g>
                  );
                })}

                {chartPoints.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="#6366f1"
                    strokeWidth="2.5"
                    points={chartPoints.map((p) => `${p.x},${p.y}`).join(" ")}
                  />
                )}

                {chartPoints.map(({ x, y, item, visitNum }, idx) => {
                  const isEdge = idx === 0 || idx === chartPoints.length - 1;
                  const showTick = isEdge || idx % labelStep === 0;
                  const prevSev = idx > 0 ? chartPoints[idx - 1].item.severity_level : item.severity_level;
                  const showPct =
                    chartPoints.length <= 10 ||
                    isEdge ||
                    item.severity_level !== prevSev ||
                    idx % labelStep === 0;

                  return (
                    <g key={item.id}>
                      <title>{`Visit #${visitNum} (${item.eye_label}): Stage ${item.severity_level} - ${item.predictions} (${item.confidence_score}%)`}</title>
                      <circle
                        cx={x}
                        cy={y}
                        r="5.5"
                        fill={item.severity_level >= 2 ? "#f59e0b" : "#6366f1"}
                        stroke="#ffffff"
                        strokeWidth="1.8"
                      />
                      {showPct && (
                        <text
                          x={x}
                          y={y - 10}
                          textAnchor="middle"
                          fill="#e2e8f0"
                          fontSize="10"
                          fontFamily="monospace"
                        >
                          {Math.round(item.confidence_score)}%
                        </text>
                      )}
                      {showTick && (
                        <text
                          x={x}
                          y="174"
                          textAnchor="middle"
                          fill="#94a3b8"
                          fontSize="10"
                          fontFamily="monospace"
                        >
                          V{visitNum}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>
          </section>

          {/* Before vs Now Side-by-Side Visit Comparison */}
          {filteredScreenings.length >= 2 &&
            effectiveBaseline &&
            effectiveFollowup && (
              <section className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-200">
                      Before vs. Now — Visit Comparison
                    </h3>
                    <p className="text-xs text-slate-400">
                      Compare any two saved visits side-by-side (Original + Grad-CAM)
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <label className="flex items-center gap-1.5">
                      <span className="text-slate-400">Baseline:</span>
                      <select
                        value={effectiveBaseline.id}
                        onChange={(e) => setBaselineId(Number(e.target.value))}
                        className="px-2.5 py-1 rounded bg-slate-950 border border-slate-700 text-slate-200"
                      >
                        {filteredScreenings.map((s, idx) => (
                          <option key={s.id} value={s.id}>
                            Visit #{idx + 1} — {s.predictions} ({s.confidence_score}%)
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="flex items-center gap-1.5">
                      <span className="text-slate-400">Follow-up:</span>
                      <select
                        value={effectiveFollowup.id}
                        onChange={(e) => setFollowupId(Number(e.target.value))}
                        className="px-2.5 py-1 rounded bg-slate-950 border border-slate-700 text-slate-200"
                      >
                        {filteredScreenings.map((s, idx) => (
                          <option key={s.id} value={s.id}>
                            Visit #{idx + 1} — {s.predictions} ({s.confidence_score}%)
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {[
                    { title: "Baseline Visit (Earlier)", visit: effectiveBaseline },
                    { title: "Follow-Up Visit (Latest)", visit: effectiveFollowup },
                  ].map(({ title, visit }) => {
                    const meta =
                      SEVERITY_META[visit.severity_level] ?? SEVERITY_META[0];
                    return (
                      <div
                        key={`${title}-${visit.id}`}
                        className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div>
                            <p className="text-xs font-semibold text-indigo-300">
                              {title}
                            </p>
                            <p className="text-[11px] text-slate-400">
                              {formatDateTime(visit.created_at)} • {visit.eye_label}
                            </p>
                          </div>
                          <span
                            className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${meta.badge}`}
                          >
                            {visit.predictions} (S{visit.severity_level})
                          </span>
                        </div>

                        <div className="grid grid-cols-2 gap-2">
                          {visit.original_resized_base64 && (
                            <div className="space-y-1">
                              <p className="text-[10px] text-slate-400">Fundus</p>
                              <img
                                src={visit.original_resized_base64}
                                alt={`${title} fundus`}
                                className="w-full h-36 object-contain rounded bg-black border border-slate-800"
                              />
                            </div>
                          )}
                          {visit.heatmap_base64 && (
                            <div className="space-y-1">
                              <p className="text-[10px] text-slate-400">Grad-CAM</p>
                              <img
                                src={visit.heatmap_base64}
                                alt={`${title} heatmap`}
                                className="w-full h-36 object-contain rounded bg-black border border-slate-800"
                              />
                            </div>
                          )}
                        </div>

                        <div className="flex items-center justify-between text-xs pt-1 border-t border-slate-800">
                          <span className="text-slate-300">
                            Confidence:{" "}
                            <strong className="font-mono">
                              {visit.confidence_score}%
                            </strong>
                          </span>
                          <span className="text-slate-400">
                            Uncertainty:{" "}
                            <strong className="font-mono">
                              ±{visit.clinical_uncertainty}%
                            </strong>
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            )}

          {/* Full Visit Table */}
          <section className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-200">
              All Recorded Visits ({filteredScreenings.length})
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Visit</th>
                    <th className="py-2 pr-4">Date &amp; Time</th>
                    <th className="py-2 pr-4">Eye</th>
                    <th className="py-2 pr-4">File</th>
                    <th className="py-2 pr-4">Stage</th>
                    <th className="py-2 pr-4">Confidence</th>
                    <th className="py-2 pr-4">Doubt (±)</th>
                    <th className="py-2 pr-4">Doctor Review</th>
                    <th className="py-2">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredScreenings.map((item, idx) => {
                    const meta =
                      SEVERITY_META[item.severity_level] ?? SEVERITY_META[0];
                    const isEditing = editingReviewId === item.id;
                    return (
                      <tr key={item.id} className="text-slate-300 align-top">
                        <td className="py-2.5 pr-4 font-mono text-indigo-300">
                          #{idx + 1}
                        </td>
                        <td className="py-2.5 pr-4 text-slate-400">
                          {formatDateTime(item.created_at)}
                        </td>
                        <td className="py-2.5 pr-4">{item.eye_label}</td>
                        <td className="py-2.5 pr-4 font-mono">{item.file_name}</td>
                        <td className="py-2.5 pr-4">
                          <span
                            className={`px-2 py-0.5 rounded-full text-[11px] font-medium border ${meta.badge}`}
                          >
                            {item.predictions} (S{item.severity_level})
                          </span>
                        </td>
                        <td className="py-2.5 pr-4 font-mono">
                          {item.confidence_score}%
                        </td>
                        <td className="py-2.5 pr-4 font-mono">
                          ±{item.clinical_uncertainty}%
                        </td>
                        <td className="py-2.5 pr-4 min-w-[200px]">
                          {isEditing ? (
                            <div className="space-y-1.5">
                              <select
                                value={draftStatus}
                                onChange={(e) => setDraftStatus(e.target.value)}
                                className="w-full px-2 py-1 rounded bg-slate-950 border border-slate-700 text-[11px] text-slate-200"
                              >
                                <option value="Pending Review">Pending Review</option>
                                <option value="Confirmed">Confirmed</option>
                                <option value="Referred to Specialist">Referred to Specialist</option>
                                <option value="Retest Advised">Retest Advised</option>
                              </select>
                              <input
                                type="text"
                                placeholder="Add clinical remark..."
                                value={draftNote}
                                onChange={(e) => setDraftNote(e.target.value)}
                                className="w-full px-2 py-1 rounded bg-slate-950 border border-slate-700 text-[11px] text-slate-200"
                              />
                              <input
                                type="date"
                                aria-label="Next follow-up date"
                                value={draftFollowUp}
                                onChange={(e) => setDraftFollowUp(e.target.value)}
                                className="w-full px-2 py-1 rounded bg-slate-950 border border-slate-700 text-[11px] text-slate-200"
                              />
                              <div className="flex gap-2">
                                <button
                                  type="button"
                                  disabled={savingReview}
                                  onClick={async () => {
                                    setSavingReview(true);
                                    await onUpdateReview(item.id, draftStatus, draftNote, draftFollowUp);
                                    setSavingReview(false);
                                    setEditingReviewId(null);
                                  }}
                                  className="px-2 py-0.5 rounded bg-indigo-600 hover:bg-indigo-500 text-white text-[10px] font-medium"
                                >
                                  {savingReview ? "Saving..." : "Save"}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setEditingReviewId(null)}
                                  className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px]"
                                >
                                  Cancel
                                </button>
                              </div>
                            </div>
                          ) : (
                            <div className="space-y-1">
                              <span className="inline-block px-2 py-0.5 rounded bg-slate-950 border border-slate-700 text-[10px] text-slate-200">
                                {item.review_status || "Pending Review"}
                              </span>
                              {item.doctor_note && (
                                <p className="text-[11px] text-slate-400">
                                  {item.doctor_note}
                                </p>
                              )}
                              {item.follow_up_date && (
                                <p className="text-[10px] text-indigo-300 font-mono">
                                  Follow-up: {item.follow_up_date}
                                </p>
                              )}
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 space-x-2 whitespace-nowrap">
                          {!isEditing && (
                            <button
                              type="button"
                              onClick={() => {
                                setEditingReviewId(item.id);
                                setDraftStatus(item.review_status || "Pending Review");
                                setDraftNote(item.doctor_note || "");
                                setDraftFollowUp(item.follow_up_date || "");
                              }}
                              className="text-indigo-400 hover:text-indigo-300 text-[11px]"
                            >
                              Add Note
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => onDeleteScreening(item.id)}
                            className="text-rose-400 hover:text-rose-300 text-[11px]"
                          >
                            Delete
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
