"use client";

import { useMemo } from "react";
import {
  PatientProfile,
  SEVERITY_META,
  StoredScreening,
} from "../types/diagnosis";

interface PatientPortalViewProps {
  patient: PatientProfile;
  screenings: StoredScreening[];
  loading: boolean;
}

function formatDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function PatientPortalView({
  patient,
  screenings,
  loading,
}: PatientPortalViewProps) {
  const latest =
    screenings.length > 0 ? screenings[screenings.length - 1] : null;
  const latestMeta = latest
    ? SEVERITY_META[latest.severity_level] ?? SEVERITY_META[0]
    : null;

  const chartWidth = Math.max(620, screenings.length * 64 + 80);
  const labelStep = Math.max(1, Math.ceil(screenings.length / 8));

  const chartPoints = useMemo(() => {
    const padX = 52;
    const usableW = chartWidth - padX * 2;
    return screenings.map((item, idx) => {
      const x =
        screenings.length === 1
          ? chartWidth / 2
          : padX + (idx / (screenings.length - 1)) * usableW;
      const y = 26 + ((4 - item.severity_level) / 4) * 114;
      return { x, y, item, visitNum: idx + 1 };
    });
  }, [screenings, chartWidth]);

  return (
    <div className="space-y-6">
      {/* Patient Profile Banner */}
      <section className="print-card bg-slate-900/85 border border-slate-800 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
              My Personal Eye Report
            </span>
            <span className="font-mono text-xs text-indigo-300">
              {patient.patient_code}
            </span>
          </div>
          <h2 className="text-xl font-bold text-slate-100">
            Welcome, {patient.name}
          </h2>
          <p className="text-xs text-slate-400">
            Age: {patient.age ?? "—"} yrs • Diabetes Since:{" "}
            {patient.diabetes_years ?? "—"} yrs • Clinic:{" "}
            {patient.clinic_name || "RetinaGuard Eye Clinic"}
          </p>
        </div>

        <div className="no-print flex items-center gap-2">
          <button
            type="button"
            onClick={() => window.print()}
            className="px-4 py-2 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition"
          >
            Download Report (PDF)
          </button>
        </div>
      </section>

      {loading ? (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-8 text-center text-sm text-slate-400">
          Loading your retinal screening records...
        </div>
      ) : screenings.length === 0 ? (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-8 text-center space-y-2">
          <p className="text-sm font-medium text-slate-200">
            No retinal screening scans have been uploaded to your record yet.
          </p>
          <p className="text-xs text-slate-400">
            Retinal fundus scans are captured and uploaded by your clinic doctor or optometrist during eye check-ups.
          </p>
        </div>
      ) : (
        <>
          {/* Latest Diagnosis & Doctor Guidance */}
          {latest && latestMeta && (
            <section className="print-card grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-2">
                <p className="text-[11px] uppercase tracking-wider text-slate-400">
                  Latest Screening Status ({formatDate(latest.created_at)})
                </p>
                <div className="flex items-center gap-3 flex-wrap">
                  <span
                    className={`px-3 py-1 rounded-full text-sm font-semibold border ${latestMeta.badge}`}
                  >
                    {latest.predictions} (Stage {latest.severity_level})
                  </span>
                  <span className="text-xs font-mono text-slate-300">
                    Confidence: {latest.confidence_score}% (±
                    {latest.clinical_uncertainty}%)
                  </span>
                </div>
                <p className="text-xs text-slate-400 pt-1">
                  {latest.triage?.recommendation || latestMeta.clinicalNote}
                </p>
              </div>

              <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-2">
                <p className="text-[11px] uppercase tracking-wider text-slate-400">
                  Doctor Note &amp; Status
                </p>
                <div className="flex items-center gap-2">
                  <span className="px-2.5 py-0.5 rounded bg-slate-950 border border-slate-700 text-xs font-semibold text-indigo-300">
                    {latest.review_status || "Pending Review"}
                  </span>
                  <span className="text-xs text-slate-400">
                    • {latest.eye_label}
                  </span>
                </div>
                <p className="text-xs text-slate-200 pt-1">
                  {latest.doctor_note
                    ? latest.doctor_note
                    : "Your clinic specialist has not added a custom remark yet. Follow routine screening advice shown on the left."}
                </p>
                {latest.follow_up_date && (
                  <p className="text-xs font-mono text-emerald-300 pt-1">
                    Recommended Follow-Up: {latest.follow_up_date}
                  </p>
                )}
              </div>
            </section>
          )}

          {/* Progression Chart */}
          <section className="print-card bg-slate-900/90 border border-slate-800 rounded-xl p-5 space-y-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-200">
                My Retinal Severity Progression ({screenings.length} Visits)
              </h3>
              <p className="text-xs text-slate-400">
                Stage 0 = No DR (Healthy) • Stage 4 = Proliferative DR
              </p>
            </div>
            <div className="overflow-x-auto pb-1">
              <svg
                viewBox={`0 0 ${chartWidth} 190`}
                style={{ minWidth: `${Math.max(460, Math.min(chartWidth, 1200))}px` }}
                className="w-full h-48 bg-slate-950 rounded-xl border border-slate-800"
              >
                {[0, 1, 2, 3, 4].map((st) => {
                  const y = 26 + ((4 - st) / 4) * 114;
                  return (
                    <g key={st}>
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
                        S{st}
                      </text>
                    </g>
                  );
                })}
                {chartPoints.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="#10b981"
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
                      <title>{`Visit #${visitNum}: Stage ${item.severity_level} - ${item.predictions} (${item.confidence_score}%)`}</title>
                      <circle
                        cx={x}
                        cy={y}
                        r="5.5"
                        fill={item.severity_level >= 2 ? "#f59e0b" : "#10b981"}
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

          {/* Past Screening Reports Cards */}
          <section className="space-y-3">
            <h3 className="text-sm font-semibold text-slate-200">
              My Past Eye Visits &amp; AI Heatmaps
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {screenings.map((item, idx) => {
                const meta =
                  SEVERITY_META[item.severity_level] ?? SEVERITY_META[0];
                return (
                  <div
                    key={item.id}
                    className="print-card bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <p className="text-xs font-semibold text-indigo-300">
                          Visit #{idx + 1} • {item.eye_label}
                        </p>
                        <p className="text-[11px] text-slate-400">
                          {formatDate(item.created_at)}
                        </p>
                      </div>
                      <span
                        className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${meta.badge}`}
                      >
                        {item.predictions} (S{item.severity_level})
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      {item.original_resized_base64 && (
                        <div className="space-y-1">
                          <p className="text-[10px] text-slate-400">
                            Fundus Scan
                          </p>
                          <img
                            src={item.original_resized_base64}
                            alt="Fundus scan"
                            className="w-full h-36 object-contain rounded bg-black border border-slate-800"
                          />
                        </div>
                      )}
                      {item.heatmap_base64 && (
                        <div className="space-y-1">
                          <p className="text-[10px] text-slate-400">
                            Grad-CAM Focus
                          </p>
                          <img
                            src={item.heatmap_base64}
                            alt="Grad-CAM heatmap"
                            className="w-full h-36 object-contain rounded bg-black border border-slate-800"
                          />
                        </div>
                      )}
                    </div>

                    <div className="text-xs border-t border-slate-800 pt-2 space-y-1">
                      <div className="flex justify-between text-slate-300">
                        <span>Confidence: {item.confidence_score}%</span>
                        <span>Uncertainty: ±{item.clinical_uncertainty}%</span>
                      </div>
                      <p className="text-[11px] text-slate-400">
                        <strong>Status:</strong>{" "}
                        {item.review_status || "Pending Review"}
                        {item.doctor_note ? ` — ${item.doctor_note}` : ""}
                      </p>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </>
      )}

      <footer className="text-[11px] text-slate-500 border-t border-slate-800 pt-4">
        Privacy Note: You can see only your own eye checkup history here. New eye scans are uploaded by your clinic doctor during checkups.
      </footer>
    </div>
  );
}
