"use client";

import { useCallback, useEffect, useState } from "react";
import AuthPortal from "./components/AuthPortal";
import EyeDiagnosticCard from "./components/EyeDiagnosticCard";
import PatientHistoryPanel from "./components/PatientHistoryPanel";
import PatientPortalView from "./components/PatientPortalView";
import {
  AuthSession,
  ClinicStats,
  DiagnosisResult,
  EyeScanState,
  HealthResponse,
  PatientContext,
  PatientProfile,
  SEVERITY_META,
  ScanHistoryItem,
  StoredScreening,
} from "./types/diagnosis";

type TabId = "overview" | "workspace" | "history" | "about";
type ScreeningMode = "single" | "bilateral";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:3000";
const SESSION_KEY = "retinaguard_auth_session_v1";

const INITIAL_SCAN: EyeScanState = {
  file: null,
  previewUrl: null,
  result: null,
  loading: false,
  error: null,
};

const REFERENCE_PRESETS = [
  {
    id: "stage0",
    label: "Stage 0 — No DR (Healthy)",
    url: "/samples/sample_stage0_nodr.png",
    fileName: "sample_stage0_nodr.png",
    mimeType: "image/png",
  },
  {
    id: "stage2",
    label: "Stage 2 — Moderate DR",
    url: "/samples/sample_stage2_moderate.png",
    fileName: "sample_stage2_moderate.png",
    mimeType: "image/png",
  },
  {
    id: "stage3",
    label: "Stage 3 — Severe DR",
    url: "/samples/sample_stage3_severe.jpg",
    fileName: "sample_stage3_severe.jpg",
    mimeType: "image/jpeg",
  },
  {
    id: "stage4",
    label: "Stage 4 — Proliferative DR",
    url: "/samples/sample_stage4_proliferative.png",
    fileName: "sample_stage4_proliferative.png",
    mimeType: "image/png",
  },
];

export default function Home() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [screeningMode, setScreeningMode] = useState<ScreeningMode>("single");

  const [patients, setPatients] = useState<PatientProfile[]>([]);
  const [selectedPatientId, setSelectedPatientId] = useState<number | null>(null);
  const [patientScreenings, setPatientScreenings] = useState<StoredScreening[]>([]);
  const [loadingScreenings, setLoadingScreenings] = useState(false);

  const [showNewPatientForm, setShowNewPatientForm] = useState(false);
  const [newPatientError, setNewPatientError] = useState<string | null>(null);
  const [creatingPatient, setCreatingPatient] = useState(false);
  const [newPatientForm, setNewPatientForm] = useState({
    patient_code: "",
    name: "",
    age: "",
    diabetes_years: "",
    clinic_name: "Primary Care Screening Camp",
    access_pin: "1234",
  });
  const [session, setSession] = useState<AuthSession | null>(null);
  const [clinicStats, setClinicStats] = useState<ClinicStats | null>(null);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const [historyFilter, setHistoryFilter] = useState<"ALL" | "URGENT" | "PENDING">("ALL");

  const [patient, setPatient] = useState<PatientContext>({
    patientId: "PT-2026-001",
    age: "54",
    diabetesYears: "8",
    clinicName: "Primary Care Screening Camp",
  });

  const [singleScan, setSingleScan] = useState<EyeScanState>(INITIAL_SCAN);
  const [rightEyeScan, setRightEyeScan] = useState<EyeScanState>(INITIAL_SCAN);
  const [leftEyeScan, setLeftEyeScan] = useState<EyeScanState>(INITIAL_SCAN);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [lightTheme, setLightTheme] = useState(true);
  const [reportTimestamp, setReportTimestamp] = useState<string>("");

  const showToast = useCallback((msg: string) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage((cur) => (cur === msg ? null : cur));
    }, 3500);
  }, []);

  const clearSession = useCallback(() => {
    setSession(null);
    setPatients([]);
    setPatientScreenings([]);
    setClinicStats(null);
    setSelectedPatientId(null);
    if (typeof window !== "undefined") {
      sessionStorage.removeItem(SESSION_KEY);
    }
  }, []);

  const toggleTheme = () => {
    setLightTheme((prev) => {
      const next = !prev;
      document.documentElement.classList.toggle("clinical-light", next);
      return next;
    });
  };

  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (res.ok) {
        const data: HealthResponse = await res.json();
        setHealth(data);
      } else {
        setHealth(null);
      }
    } catch {
      setHealth(null);
    }
  }, []);

  const fetchPatients = useCallback(
    async (preferPatientId?: number, overrideToken?: string) => {
      const token = overrideToken ?? session?.token;
      if (!token) return;
      try {
        const res = await fetch(`${API_BASE}/api/patients`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        if (res.status === 401) {
          clearSession();
          return;
        }
        if (!res.ok) return;
        const data: { patients: PatientProfile[]; stats?: ClinicStats } =
          await res.json();
        setPatients(data.patients);
        if (data.stats) setClinicStats(data.stats);

        if (data.patients.length > 0) {
          setSelectedPatientId((prevId) => {
            const targetId = preferPatientId ?? prevId ?? data.patients[0].id;
            const found =
              data.patients.find((p) => p.id === targetId) ?? data.patients[0];
            setPatient({
              patientId: `${found.name} (${found.patient_code})`,
              age: found.age !== null ? String(found.age) : "",
              diabetesYears:
                found.diabetes_years !== null
                  ? String(found.diabetes_years)
                  : "",
              clinicName: found.clinic_name ?? "",
            });
            return found.id;
          });
        }
      } catch {
        // Gateway offline; health indicator handles feedback.
      }
    },
    [session?.token, clearSession]
  );

  const fetchPatientScreenings = useCallback(
    async (patientId: number, overrideToken?: string) => {
      const token = overrideToken ?? session?.token;
      if (!token) return;
      setLoadingScreenings(true);
      try {
        const res = await fetch(
          `${API_BASE}/api/patients/${patientId}/screenings`,
          {
            headers: { Authorization: `Bearer ${token}` },
          }
        );
        if (res.status === 401) {
          clearSession();
          return;
        }
        if (res.ok) {
          const data: { screenings: StoredScreening[] } = await res.json();
          setPatientScreenings(data.screenings);
        }
      } finally {
        setLoadingScreenings(false);
      }
    },
    [session?.token, clearSession]
  );

  const handleLogin = (nextSession: AuthSession) => {
    setSession(nextSession);
    if (typeof window !== "undefined") {
      sessionStorage.setItem(SESSION_KEY, JSON.stringify(nextSession));
    }
    if (nextSession.role === "patient") {
      setSelectedPatientId(nextSession.patient.id);
      setPatient({
        patientId: `${nextSession.patient.name} (${nextSession.patient.patient_code})`,
        age:
          nextSession.patient.age !== null
            ? String(nextSession.patient.age)
            : "",
        diabetesYears:
          nextSession.patient.diabetes_years !== null
            ? String(nextSession.patient.diabetes_years)
            : "",
        clinicName: nextSession.patient.clinic_name ?? "",
      });
      fetchPatientScreenings(nextSession.patient.id, nextSession.token);
      showToast(`Signed in as ${nextSession.patient.name}`);
    } else {
      fetchPatients(undefined, nextSession.token);
      showToast("Signed in to Clinician Portal");
    }
  };

  useEffect(() => {
    setReportTimestamp(new Date().toLocaleString());
    fetchHealth();
    if (typeof window !== "undefined") {
      try {
        const saved = sessionStorage.getItem(SESSION_KEY);
        if (saved) {
          const parsed = JSON.parse(saved) as AuthSession;
          if (parsed?.token) {
            setSession(parsed);
            if (parsed.role === "doctor") {
              fetchPatients(undefined, parsed.token);
            } else {
              setSelectedPatientId(parsed.patient.id);
              fetchPatientScreenings(parsed.patient.id, parsed.token);
            }
          }
        }
      } catch {
        sessionStorage.removeItem(SESSION_KEY);
      }
    }
  }, [fetchHealth, fetchPatients, fetchPatientScreenings]);

  useEffect(() => {
    if (session && selectedPatientId !== null) {
      fetchPatientScreenings(selectedPatientId, session.token);
    }
  }, [session, selectedPatientId, fetchPatientScreenings]);

  const handleSelectPatient = (id: number) => {
    setSelectedPatientId(id);
    const found = patients.find((p) => p.id === id);
    if (found) {
      setPatient({
        patientId: `${found.name} (${found.patient_code})`,
        age: found.age !== null ? String(found.age) : "",
        diabetesYears:
          found.diabetes_years !== null ? String(found.diabetes_years) : "",
        clinicName: found.clinic_name ?? "",
      });
    }
  };

  const handleCreatePatient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!session?.token) return;
    setCreatingPatient(true);
    setNewPatientError(null);
    try {
      const res = await fetch(`${API_BASE}/api/patients`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${session.token}`,
        },
        body: JSON.stringify(newPatientForm),
      });
      if (res.status === 401) {
        clearSession();
        return;
      }
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.error || "Failed to create patient.");
      }
      const created: PatientProfile = payload.patient;
      setNewPatientForm({
        patient_code: "",
        name: "",
        age: "",
        diabetes_years: "",
        clinic_name: "Primary Care Screening Camp",
        access_pin: "1234",
      });
      setShowNewPatientForm(false);
      await fetchPatients(created.id);
      showToast(`Registered ${created.name} (${created.patient_code})`);
    } catch (err) {
      setNewPatientError(
        err instanceof Error ? err.message : "Could not create patient."
      );
    } finally {
      setCreatingPatient(false);
    }
  };

  const handleDeleteScreening = async (screeningId: number) => {
    if (!session?.token) return;
    const res = await fetch(`${API_BASE}/api/screenings/${screeningId}`, {
      method: "DELETE",
      headers: { Authorization: `Bearer ${session.token}` },
    });
    if (res.status === 401) {
      clearSession();
      return;
    }
    if (res.ok && selectedPatientId !== null) {
      await fetchPatientScreenings(selectedPatientId);
      await fetchPatients(selectedPatientId);
      showToast(`Deleted screening #${screeningId}`);
    }
  };

  const handleUpdateScreeningReview = async (
    screeningId: number,
    reviewStatus: string,
    doctorNote: string,
    followUpDate: string
  ) => {
    if (!session?.token) return;
    const res = await fetch(`${API_BASE}/api/screenings/${screeningId}/review`, {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${session.token}`,
      },
      body: JSON.stringify({
        review_status: reviewStatus,
        doctor_note: doctorNote,
        follow_up_date: followUpDate,
      }),
    });
    if (res.status === 401) {
      clearSession();
      return;
    }
    if (res.ok && selectedPatientId !== null) {
      await Promise.all([
        fetchPatientScreenings(selectedPatientId),
        fetchPatients(selectedPatientId),
      ]);
      showToast("Clinician review & follow-up saved");
    }
  };

  const updateScanFile = (
    setter: React.Dispatch<React.SetStateAction<EyeScanState>>,
    file: File
  ) => {
    setter((prev) => {
      if (prev.previewUrl) URL.revokeObjectURL(prev.previewUrl);
      return {
        file,
        previewUrl: URL.createObjectURL(file),
        result: null,
        loading: false,
        error: null,
      };
    });
  };

  const runDiagnosis = async (
    file: File,
    eyeLabel: ScanHistoryItem["eyeLabel"],
    setter: React.Dispatch<React.SetStateAction<EyeScanState>>
  ) => {
    setter((prev) => ({ ...prev, loading: true, error: null }));

    try {
      const formData = new FormData();
      formData.append("retina_image", file);
      if (selectedPatientId !== null) {
        formData.append("patient_id", String(selectedPatientId));
      }
      formData.append("eye_label", eyeLabel);

      const res = await fetch(`${API_BASE}/api/diagnose`, {
        method: "POST",
        headers: session?.token
          ? { Authorization: `Bearer ${session.token}` }
          : undefined,
        body: formData,
      });

      if (res.status === 401) {
        clearSession();
        return;
      }

      if (!res.ok) {
        const errPayload = await res.json().catch(() => null);
        throw new Error(
          errPayload?.error ||
            errPayload?.detail ||
            `Server responded with status ${res.status}`
        );
      }

      const data: DiagnosisResult = await res.json();
      setter((prev) => ({ ...prev, result: data, loading: false }));

      if (selectedPatientId !== null) {
        await Promise.all([
          fetchPatientScreenings(selectedPatientId),
          fetchPatients(selectedPatientId),
        ]);
        showToast(`Saved ${eyeLabel}: ${data.predictions}`);
      }
    } catch (err) {
      setter((prev) => ({
        ...prev,
        loading: false,
        error:
          err instanceof Error
            ? err.message
            : "Failed to connect to the API gateway.",
      }));
    }
  };

  const handleSelectPreset = async (
    preset: (typeof REFERENCE_PRESETS)[number],
    setter: React.Dispatch<React.SetStateAction<EyeScanState>> = setSingleScan
  ) => {
    try {
      const resp = await fetch(preset.url);
      const blob = await resp.blob();
      const sampleFile = new File([blob], preset.fileName, {
        type: preset.mimeType,
      });

      setActiveTab("workspace");
      updateScanFile(setter, sampleFile);
    } catch {
      setter((prev) => ({
        ...prev,
        error: "Unable to load reference scan from public/samples.",
      }));
    }
  };

  const handleAnalyzeBoth = async () => {
    const tasks: Promise<void>[] = [];
    if (rightEyeScan.file) {
      tasks.push(
        runDiagnosis(rightEyeScan.file, "Right Eye (OD)", setRightEyeScan)
      );
    }
    if (leftEyeScan.file) {
      tasks.push(
        runDiagnosis(leftEyeScan.file, "Left Eye (OS)", setLeftEyeScan)
      );
    }
    await Promise.all(tasks);
  };

  const handleTabKeyDown = (
    e: React.KeyboardEvent<HTMLElement>,
    current: TabId
  ) => {
    const order: TabId[] = ["overview", "workspace", "history", "about"];
    const idx = order.indexOf(current);
    if (e.key === "ArrowRight") {
      e.preventDefault();
      setActiveTab(order[(idx + 1) % order.length]);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setActiveTab(order[(idx - 1 + order.length) % order.length]);
    }
  };

  const hasPrintableResult =
    screeningMode === "single"
      ? Boolean(singleScan.result)
      : Boolean(rightEyeScan.result || leftEyeScan.result);

  const aiConnected = health?.ai_service?.status === "ok";
  const activePatientObj = patients.find((p) => p.id === selectedPatientId) ?? null;

  const odSev = rightEyeScan.result?.severity_level ?? -1;
  const osSev = leftEyeScan.result?.severity_level ?? -1;
  const bilateralMaxSev = Math.max(odSev, osSev);
  const bilateralSummaryMeta =
    bilateralMaxSev >= 0 ? SEVERITY_META[bilateralMaxSev] ?? SEVERITY_META[0] : null;
  const bilateralSummaryLabel =
    bilateralMaxSev >= 0
      ? ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"][bilateralMaxSev]
      : null;

  const openFilteredHistory = (f: "ALL" | "URGENT" | "PENDING") => {
    setHistoryFilter(f);
    setActiveTab("history");
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 px-4 sm:px-6 py-8">
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Print-only Clinical Report Header */}
        <div className="hidden print-only border-b border-slate-300 pb-4 mb-6">
          <div className="flex justify-between items-start">
            <div>
              <h1 className="text-xl font-bold text-slate-900">
                RetinaGuard AI — Eye Screening Report
              </h1>
              <p className="text-xs text-slate-600">
                AI Stage Detection • Confidence Check • Focus Heatmap
              </p>
            </div>
            <div className="text-right text-xs text-slate-600">
              <p>Generated: {reportTimestamp || "—"}</p>
              <p>Clinic: {patient.clinicName || "—"}</p>
            </div>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-4 text-xs text-slate-800 bg-slate-100 p-3 rounded">
            <p>
              <strong>Patient:</strong> {patient.patientId || "—"}
            </p>
            <p>
              <strong>Age:</strong> {patient.age ? `${patient.age} yrs` : "—"}
            </p>
            <p>
              <strong>Diabetes Duration:</strong>{" "}
              {patient.diabetesYears ? `${patient.diabetesYears} yrs` : "—"}
            </p>
          </div>
        </div>

        {/* Sticky Website Navigation Bar */}
        <header className="no-print sticky top-0 z-40 -mx-4 sm:-mx-6 px-4 sm:px-6 py-3.5 bg-slate-950/90 backdrop-blur-md border-b border-slate-800 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex items-center justify-between gap-4">
            <button
              type="button"
              onClick={() => session?.role === "doctor" && setActiveTab("overview")}
              className="flex items-center gap-2.5 text-left cursor-pointer"
            >
              <div className="h-9 w-9 rounded-xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center text-indigo-400">
                <svg
                  className="w-5 h-5"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth={1.8}
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z"
                  />
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"
                  />
                </svg>
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-lg font-bold tracking-tight text-slate-100">
                    RetinaGuard AI
                  </span>
                  <span className="hidden sm:inline-block px-2 py-0.5 rounded-full text-[10px] font-medium bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
                    Eye Screening
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 hidden sm:block">
                  Diabetic Retinopathy Detection &amp; Patient Care
                </p>
              </div>
            </button>

            <div
              className={`lg:hidden px-2.5 py-1 rounded-full text-[11px] border flex items-center gap-1.5 ${
                aiConnected
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-amber-500/10 border-amber-500/30 text-amber-300"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  aiConnected ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              {aiConnected ? "AI Online" : "Connecting..."}
            </div>
          </div>

          {/* Center Website Nav Links (when Doctor logged in) */}
          {session?.role === "doctor" && (
            <nav
              role="tablist"
              aria-label="Website navigation"
              onKeyDown={(e) => handleTabKeyDown(e, activeTab)}
              className="flex items-center gap-1 bg-slate-900 p-1 rounded-xl border border-slate-800 overflow-x-auto"
            >
              {(
                [
                  { id: "overview", label: "Home" },
                  { id: "workspace", label: "Scan & Check" },
                  { id: "history", label: `Patients (${patients.length})` },
                  { id: "about", label: "Model & Accuracy" },
                ] as const
              ).map((nav) => {
                const selected = activeTab === nav.id;
                return (
                  <button
                    key={nav.id}
                    type="button"
                    role="tab"
                    id={`tab-${nav.id}`}
                    aria-selected={selected}
                    onClick={() => setActiveTab(nav.id)}
                    className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap transition cursor-pointer ${
                      selected
                        ? "bg-indigo-600 text-white"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {nav.label}
                  </button>
                );
              })}
            </nav>
          )}

          {/* Right Controls: AI Status, Theme, Print, Logout */}
          <div className="flex flex-wrap items-center gap-2">
            <div
              className={`hidden lg:flex px-2.5 py-1.5 rounded-lg text-xs border items-center gap-2 ${
                aiConnected
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-amber-500/10 border-amber-500/30 text-amber-300"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  aiConnected ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              {aiConnected ? "AI Ready" : "Checking AI..."}
            </div>
            <button
              type="button"
              onClick={toggleTheme}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition cursor-pointer"
            >
              {lightTheme ? "Dark Mode" : "Light Mode"}
            </button>
            {hasPrintableResult && session?.role === "doctor" && activeTab === "workspace" && (
              <button
                type="button"
                onClick={() => window.print()}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 transition cursor-pointer"
              >
                Print PDF
              </button>
            )}
            {session && (
              <button
                type="button"
                onClick={clearSession}
                className="px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white transition cursor-pointer"
              >
                Logout
              </button>
            )}
          </div>
        </header>

        {toastMessage && (
          <div className="no-print fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-xl bg-emerald-600 text-white text-xs font-semibold shadow-lg shadow-emerald-950/50 border border-emerald-400/40 animate-page-enter">
            {toastMessage}
          </div>
        )}

        {!session ? (
          <AuthPortal apiBase={API_BASE} onLogin={handleLogin} />
        ) : session.role === "patient" ? (
          <div className="animate-page-enter">
            <PatientPortalView
              patient={session.patient}
              screenings={patientScreenings}
              loading={loadingScreenings}
            />
          </div>
        ) : (
          <>
        {/* VIEW 1: Home / Dashboard Overview */}
        <div
          role="tabpanel"
          aria-labelledby="tab-overview"
          hidden={activeTab !== "overview"}
          className="animate-page-enter space-y-6"
        >
          {/* Welcome Hero + Quick Actions */}
          <section className="bg-slate-900/90 border border-slate-800 rounded-2xl p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1.5">
              <p className="text-xs font-semibold text-indigo-300 uppercase tracking-wider">
                Welcome Back, Doctor
              </p>
              <h2 className="text-2xl font-bold text-slate-100">
                Clinic Eye Screening Overview
              </h2>
              <p className="text-xs text-slate-400 max-w-xl">
                Start a new eye scan check, review patients flagged as High Risk, or compare past checkups in one click.
              </p>
            </div>
            <div className="flex flex-wrap gap-2.5 shrink-0">
              <button
                type="button"
                onClick={() => setActiveTab("workspace")}
                className="px-4 py-2.5 rounded-xl text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition cursor-pointer"
              >
                + Check New Eye Scan
              </button>
              <button
                type="button"
                onClick={() => openFilteredHistory("URGENT")}
                className="px-4 py-2.5 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition cursor-pointer"
              >
                View High-Risk Cases
              </button>
            </div>
          </section>

          {/* 4 Interactive KPI Summary Cards */}
          {clinicStats && (
            <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <button
                type="button"
                onClick={() => openFilteredHistory("ALL")}
                className="card-hover text-left bg-slate-900/80 hover:border-indigo-500/50 border border-slate-800 rounded-xl px-5 py-4 cursor-pointer"
              >
                <p className="text-[11px] uppercase tracking-wider text-slate-400">
                  Total Patients
                </p>
                <div className="flex items-baseline justify-between mt-1">
                  <p className="text-2xl font-bold text-slate-100">
                    {clinicStats.total_patients}
                  </p>
                  <span className="text-[11px] text-indigo-300 font-medium">
                    View All →
                  </span>
                </div>
              </button>
              <button
                type="button"
                onClick={() => openFilteredHistory("ALL")}
                className="card-hover text-left bg-slate-900/80 hover:border-indigo-500/50 border border-slate-800 rounded-xl px-5 py-4 cursor-pointer"
              >
                <p className="text-[11px] uppercase tracking-wider text-slate-400">
                  Total Scans Checked
                </p>
                <div className="flex items-baseline justify-between mt-1">
                  <p className="text-2xl font-bold text-slate-100">
                    {clinicStats.total_screenings}
                  </p>
                  <span className="text-[11px] text-indigo-300 font-medium">
                    History →
                  </span>
                </div>
              </button>
              <button
                type="button"
                onClick={() => openFilteredHistory("URGENT")}
                className="card-hover text-left bg-amber-950/20 hover:border-amber-400 border border-amber-500/30 rounded-xl px-5 py-4 cursor-pointer"
              >
                <p className="text-[11px] uppercase tracking-wider text-amber-300">
                  High Risk Patients
                </p>
                <div className="flex items-baseline justify-between mt-1">
                  <p className="text-2xl font-bold text-amber-300">
                    {clinicStats.referable_alerts}
                  </p>
                  <span className="text-[11px] text-amber-300 font-medium">
                    Check Cases →
                  </span>
                </div>
              </button>
              <button
                type="button"
                onClick={() => openFilteredHistory("PENDING")}
                className="card-hover text-left bg-indigo-950/20 hover:border-indigo-400 border border-indigo-500/30 rounded-xl px-5 py-4 cursor-pointer"
              >
                <p className="text-[11px] uppercase tracking-wider text-indigo-300">
                  Waiting Doctor Review
                </p>
                <div className="flex items-baseline justify-between mt-1">
                  <p className="text-2xl font-bold text-indigo-300">
                    {clinicStats.pending_reviews}
                  </p>
                  <span className="text-[11px] text-indigo-300 font-medium">
                    Open Queue →
                  </span>
                </div>
              </button>
            </section>
          )}

          {/* Quick Patient Directory Snapshot */}
          <section className="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-slate-100">
                  Recent Patients &amp; Latest Stage
                </h3>
                <p className="text-xs text-slate-400">
                  Click any patient to view their full history or scan a new eye image
                </p>
              </div>
              <button
                type="button"
                onClick={() => openFilteredHistory("ALL")}
                className="text-xs font-semibold text-indigo-300 hover:underline cursor-pointer"
              >
                Open Full Directory →
              </button>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Patient ID</th>
                    <th className="py-2 pr-4">Name</th>
                    <th className="py-2 pr-4">Age / Diabetes</th>
                    <th className="py-2 pr-4">Scans</th>
                    <th className="py-2 pr-4">Latest Result</th>
                    <th className="py-2 pr-4">Status</th>
                    <th className="py-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {patients.map((p) => {
                    const meta =
                      p.latest_severity !== null && p.latest_severity !== undefined
                        ? SEVERITY_META[p.latest_severity] ?? SEVERITY_META[0]
                        : null;
                    return (
                      <tr key={p.id} className="text-slate-300">
                        <td className="py-2.5 pr-4 font-mono text-indigo-300">
                          {p.patient_code}
                        </td>
                        <td className="py-2.5 pr-4 font-semibold text-slate-100">
                          {p.name}
                        </td>
                        <td className="py-2.5 pr-4 text-slate-400">
                          {p.age ? `${p.age}y` : "—"} • {p.diabetes_years ? `${p.diabetes_years}y DM` : "—"}
                        </td>
                        <td className="py-2.5 pr-4 font-mono">{p.total_scans ?? 0}</td>
                        <td className="py-2.5 pr-4">
                          {meta && p.latest_prediction ? (
                            <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium border ${meta.badge}`}>
                              {p.latest_prediction}
                            </span>
                          ) : (
                            <span className="text-slate-400">No scans yet</span>
                          )}
                        </td>
                        <td className="py-2.5 pr-4 text-slate-400">
                          {p.latest_review_status || "Pending Review"}
                        </td>
                        <td className="py-2.5 text-right space-x-2 whitespace-nowrap">
                          <button
                            type="button"
                            onClick={() => {
                              handleSelectPatient(p.id);
                              setActiveTab("workspace");
                            }}
                            className="px-2.5 py-1 rounded-lg bg-indigo-600 text-white text-[11px] font-medium cursor-pointer"
                          >
                            Scan
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              handleSelectPatient(p.id);
                              openFilteredHistory("ALL");
                            }}
                            className="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-200 border border-slate-700 text-[11px] font-medium cursor-pointer"
                          >
                            History
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>

        {/* VIEW 2: Scan & Check Workspace */}
        <div
          role="tabpanel"
          aria-labelledby="tab-workspace"
          hidden={activeTab !== "workspace"}
          className="animate-page-enter"
        >
          <div className="space-y-6">
            {/* Active Patient Selector + Screening Mode */}
            <section className="no-print bg-slate-900/70 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-slate-100">
                    Select Patient &amp; Scan Mode
                  </h2>
                  <p className="text-xs text-slate-400">
                    Every checked scan is saved automatically to the selected patient&apos;s record
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
                    <button
                      type="button"
                      onClick={() => setScreeningMode("single")}
                      className={`px-3 py-1 rounded-md text-xs font-medium transition ${
                        screeningMode === "single"
                          ? "bg-indigo-600 text-white"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Single Eye
                    </button>
                    <button
                      type="button"
                      onClick={() => setScreeningMode("bilateral")}
                      className={`px-3 py-1 rounded-md text-xs font-medium transition ${
                        screeningMode === "bilateral"
                          ? "bg-indigo-600 text-white"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Both Eyes (R + L)
                    </button>
                  </div>
                </div>
              </div>

              <div className="flex flex-col sm:flex-row items-stretch sm:items-end gap-3">
                <label className="flex-1 space-y-1 text-xs">
                  <span className="text-slate-400">Select Patient</span>
                  <select
                    value={selectedPatientId ?? ""}
                    onChange={(e) => handleSelectPatient(Number(e.target.value))}
                    className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100 focus:outline-none focus:border-indigo-500"
                  >
                    {patients.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.patient_code} — {p.name} (
                        {p.age ? `${p.age}y` : "Age —"} • {p.total_scans ?? 0}{" "}
                        saved scans)
                      </option>
                    ))}
                  </select>
                </label>

                <button
                  type="button"
                  onClick={() => setShowNewPatientForm((v) => !v)}
                  className="px-4 py-2 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 transition whitespace-nowrap"
                >
                  {showNewPatientForm ? "Close Form" : "+ New Patient"}
                </button>

                <button
                  type="button"
                  onClick={() => setActiveTab("history")}
                  className="px-4 py-2 rounded-lg text-xs font-semibold bg-indigo-500/15 hover:bg-indigo-500/25 text-indigo-300 border border-indigo-500/30 transition whitespace-nowrap"
                >
                  View Progression ({activePatientObj?.total_scans ?? 0})
                </button>
              </div>

              {/* Inline Create New Patient Form */}
              {showNewPatientForm && (
                <form
                  onSubmit={handleCreatePatient}
                  className="bg-slate-950 border border-indigo-500/30 rounded-xl p-4 space-y-3"
                >
                  <p className="text-xs font-semibold text-indigo-300">
                    Register New Patient Profile
                  </p>
                  {newPatientError && (
                    <p className="text-xs text-rose-400">{newPatientError}</p>
                  )}
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
                    <input
                      type="text"
                      required
                      placeholder="Patient ID (e.g. PT-2026-003)"
                      value={newPatientForm.patient_code}
                      onChange={(e) =>
                        setNewPatientForm({
                          ...newPatientForm,
                          patient_code: e.target.value,
                        })
                      }
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100"
                    />
                    <input
                      type="text"
                      required
                      placeholder="Full Name"
                      value={newPatientForm.name}
                      onChange={(e) =>
                        setNewPatientForm({
                          ...newPatientForm,
                          name: e.target.value,
                        })
                      }
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100"
                    />
                    <input
                      type="number"
                      min={1}
                      max={120}
                      placeholder="Age (yrs)"
                      value={newPatientForm.age}
                      onChange={(e) =>
                        setNewPatientForm({
                          ...newPatientForm,
                          age: e.target.value,
                        })
                      }
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100"
                    />
                    <input
                      type="number"
                      min={0}
                      max={90}
                      step="0.5"
                      placeholder="Diabetes (yrs)"
                      value={newPatientForm.diabetes_years}
                      onChange={(e) =>
                        setNewPatientForm({
                          ...newPatientForm,
                          diabetes_years: e.target.value,
                        })
                      }
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100"
                    />
                    <input
                      type="text"
                      placeholder="Patient PIN (1234)"
                      value={newPatientForm.access_pin}
                      onChange={(e) =>
                        setNewPatientForm({
                          ...newPatientForm,
                          access_pin: e.target.value,
                        })
                      }
                      className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-100 font-mono"
                    />
                    <button
                      type="submit"
                      disabled={creatingPatient}
                      className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition"
                    >
                      {creatingPatient ? "Saving..." : "Save Patient"}
                    </button>
                  </div>
                </form>
              )}

              {activePatientObj && (
                <div className="flex flex-wrap items-center gap-4 text-xs text-slate-400 pt-1 border-t border-slate-800/80">
                  <span>
                    <strong className="text-slate-200">{activePatientObj.name}</strong>{" "}
                    ({activePatientObj.patient_code})
                  </span>
                  <span>Age: {activePatientObj.age ?? "—"} yrs</span>
                  <span>
                    Diabetes Duration: {activePatientObj.diabetes_years ?? "—"} yrs
                  </span>
                  <span>Clinic: {activePatientObj.clinic_name || "—"}</span>
                  {activePatientObj.latest_prediction && (
                    <span className="text-indigo-300">
                      Last Result: {activePatientObj.latest_prediction}
                    </span>
                  )}
                </div>
              )}
            </section>

            {/* Single vs Bilateral Eye Diagnostic Views */}
            {screeningMode === "single" ? (
              <div className="space-y-3">
                {singleScan.result?.saved_screening_id && (
                  <div className="no-print text-xs px-4 py-2 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 flex items-center justify-between gap-2">
                    <span>
                      Saved to{" "}
                      <strong>{activePatientObj?.name ?? "patient"}</strong>{" "}
                      (Visit record #{singleScan.result.saved_screening_id})
                    </span>
                    <button
                      type="button"
                      onClick={() => setActiveTab("history")}
                      className="underline font-medium hover:text-emerald-200"
                    >
                      Compare in Progression View →
                    </button>
                  </div>
                )}
                <EyeDiagnosticCard
                  eyeLabel="Eye Scan"
                  scan={singleScan}
                  onFileSelect={(file) => updateScanFile(setSingleScan, file)}
                  onAnalyze={() =>
                    singleScan.file &&
                    runDiagnosis(singleScan.file, "Single Scan", setSingleScan)
                  }
                  samplePresets={REFERENCE_PRESETS}
                  onSelectPreset={(preset) =>
                    handleSelectPreset(preset, setSingleScan)
                  }
                />
              </div>
            ) : (
              <div className="space-y-6">
                <div className="no-print flex flex-wrap items-center justify-between gap-3 bg-indigo-950/30 border border-indigo-500/30 rounded-xl px-4 py-3">
                  <p className="text-xs text-indigo-200">
                    Both Eyes Mode: Upload Right Eye and Left Eye photos to check combined risk for{" "}
                    {activePatientObj?.name ?? "the selected patient"}.
                  </p>
                  <button
                    type="button"
                    onClick={handleAnalyzeBoth}
                    disabled={
                      (!rightEyeScan.file && !leftEyeScan.file) ||
                      rightEyeScan.loading ||
                      leftEyeScan.loading
                    }
                    className="px-4 py-2 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-500 text-white transition"
                  >
                    Check Both Eyes
                  </button>
                </div>

                {/* Both-Eyes Combined Risk Summary */}
                {bilateralSummaryMeta && bilateralSummaryLabel && (
                  <div className="print-card bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="space-y-1">
                      <p className="text-[11px] uppercase tracking-wider text-slate-400">
                        Combined Risk (Based on Higher-Risk Eye)
                      </p>
                      <div className="flex items-center gap-2.5 flex-wrap">
                        <span
                          className={`px-3 py-1 rounded-full text-xs font-semibold border ${bilateralSummaryMeta.badge}`}
                        >
                          Overall: {bilateralSummaryLabel} (Stage {bilateralMaxSev})
                        </span>
                        <span className="text-xs text-slate-300">
                          Right Eye:{" "}
                          <strong>
                            {rightEyeScan.result
                              ? `${rightEyeScan.result.predictions} (S${rightEyeScan.result.severity_level})`
                              : "Pending"}
                          </strong>{" "}
                          • Left Eye:{" "}
                          <strong>
                            {leftEyeScan.result
                              ? `${leftEyeScan.result.predictions} (S${leftEyeScan.result.severity_level})`
                              : "Pending"}
                          </strong>
                        </span>
                      </div>
                    </div>
                    <p className="text-xs text-slate-400 max-w-sm">
                      {bilateralMaxSev >= 2
                        ? "Signs of DR found in at least one eye — please book an eye doctor checkup."
                        : "No major risk found in the scanned eyes — continue regular yearly checkups."}
                    </p>
                  </div>
                )}

                <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                  <EyeDiagnosticCard
                    eyeLabel="Right Eye (OD)"
                    scan={rightEyeScan}
                    onFileSelect={(file) =>
                      updateScanFile(setRightEyeScan, file)
                    }
                    onAnalyze={() =>
                      rightEyeScan.file &&
                      runDiagnosis(
                        rightEyeScan.file,
                        "Right Eye (OD)",
                        setRightEyeScan
                      )
                    }
                    samplePresets={REFERENCE_PRESETS}
                    onSelectPreset={(preset) =>
                      handleSelectPreset(preset, setRightEyeScan)
                    }
                  />
                  <EyeDiagnosticCard
                    eyeLabel="Left Eye (OS)"
                    scan={leftEyeScan}
                    onFileSelect={(file) => updateScanFile(setLeftEyeScan, file)}
                    onAnalyze={() =>
                      leftEyeScan.file &&
                      runDiagnosis(
                        leftEyeScan.file,
                        "Left Eye (OS)",
                        setLeftEyeScan
                      )
                    }
                    samplePresets={REFERENCE_PRESETS}
                    onSelectPreset={(preset) =>
                      handleSelectPreset(preset, setLeftEyeScan)
                    }
                  />
                </div>
              </div>
            )}

            {/* Print Sign-Off & Disclaimer */}
            <div className="hidden print-only border-t border-slate-300 pt-4 mt-6 grid grid-cols-2 gap-8 text-xs text-slate-700">
              <div>
                <p className="font-semibold text-slate-900">Doctor Review &amp; Signature</p>
                <div className="mt-8 border-b border-slate-400 w-56" />
                <p className="text-[11px] text-slate-500 mt-1">Doctor Name &amp; Sign</p>
              </div>
              <div className="text-right">
                <p className="font-semibold text-slate-900">Next Checkup Date</p>
                <div className="mt-8 border-b border-slate-400 w-44 ml-auto" />
                <p className="text-[11px] text-slate-500 mt-1">Clinic Date / Stamp</p>
              </div>
            </div>

            <footer className="text-[11px] text-slate-500 border-t border-slate-800 pt-4">
              Note: This AI tool assists with quick eye screening and is not a replacement for a full eye exam. Any medium or high-risk result should be checked by an eye doctor.
            </footer>
          </div>
        </div>

        {/* VIEW 3: Patient History & Progression */}
        <div
          role="tabpanel"
          aria-labelledby="tab-history"
          hidden={activeTab !== "history"}
          className="animate-page-enter"
        >
          <PatientHistoryPanel
            patients={patients}
            selectedPatientId={selectedPatientId}
            onSelectPatient={handleSelectPatient}
            screenings={patientScreenings}
            loading={loadingScreenings}
            onDeleteScreening={handleDeleteScreening}
            onUpdateReview={handleUpdateScreeningReview}
            onGoToWorkspace={() => setActiveTab("workspace")}
            activeFilter={historyFilter}
            onChangeFilter={setHistoryFilter}
          />
        </div>

        {/* VIEW 4: Model & Accuracy (Easy-to-Explain Viva Summary) */}
        <div
          role="tabpanel"
          aria-labelledby="tab-about"
          hidden={activeTab !== "about"}
          className="animate-page-enter space-y-6"
        >
          <section className="bg-slate-900/90 border border-slate-800 rounded-2xl p-6 space-y-4">
            <div>
              <h2 className="text-xl font-bold text-slate-100">
                How RetinaGuard AI Works &amp; Accuracy Summary
              </h2>
              <p className="text-xs text-slate-400 mt-1">
                Trained across 5 international eye scan datasets (21,984 images) with quality checks, 30-pass doubt estimation, Ben Graham lesion normalization, and visual LayerCAM heatmaps.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {[
                {
                  step: "Step 1 • Quality & Camera-Free Views",
                  desc: "Rejects blurry, dark, or non-eye photos (HTTP 422), strips outer camera borders/notches, and builds both CLAHE color and Ben Graham lesion views.",
                },
                {
                  step: "Step 2 • V6 3-Model Ensemble",
                  desc: "Combines EfficientNetV2-S (320px CLAHE), ConvNeXt-Tiny (288px Ben Graham), and DenseNet-121 (320px Ben Graham) with calibrated certainty (0.0109 ECE).",
                },
                {
                  step: "Step 3 • Heatmap & Patient Log",
                  desc: "Draws a deterministic eye-only LayerCAM heatmap over affected areas and saves bilateral/single visits privately in SQLite.",
                },
              ].map((s) => (
                <div
                  key={s.step}
                  className="card-hover bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-1.5"
                >
                  <p className="text-xs font-bold text-indigo-300">{s.step}</p>
                  <p className="text-xs text-slate-300 leading-relaxed">{s.desc}</p>
                </div>
              ))}
            </div>
          </section>

          <section className="bg-slate-900/90 border border-slate-800 rounded-2xl p-6 space-y-4">
            <h3 className="text-base font-semibold text-slate-100">
              Tested Accuracy Across All 5 Global Eye Datasets (4,400 Held-Out Scans)
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {[
                { name: "APTOS 2019 (India)", acc: "83.09%", high: "98.18%", extra: "550 test scans • 0.92 QWK" },
                { name: "DDR (China)", acc: "85.44%", high: "97.44%", extra: "3,131 test scans • 0.89 QWK" },
                { name: "Messidor-2 (France)", acc: "79.77%", high: "88.55%", extra: "262 test scans • 0.96 Ref-AUC" },
                { name: "EyePACS (USA)", acc: "57.34%", high: "70.06%", extra: "354 balanced • 0.96 Ref-AUC" },
                { name: "IDRiD (India)", acc: "60.19%", high: "82.35%", extra: "103 test scans • 0.94 Ref-AUC" },
                { name: "All 5 Combined", acc: "81.95%", high: "96.41%", extra: "4,400 scans • 0.98 Ref-AUC" },
              ].map((d) => (
                <div
                  key={d.name}
                  className="card-hover bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-1.5"
                >
                  <p className="text-xs font-bold text-slate-100">{d.name}</p>
                  <p className="text-xl font-bold text-indigo-300">{d.acc}</p>
                  <p className="text-[11px] text-emerald-300 font-medium">
                    Certain Cases (@50%): {d.high}
                  </p>
                  <p className="text-[10px] text-slate-400">{d.extra}</p>
                </div>
              ))}
            </div>
          </section>
        </div>
          </>
        )}
      </div>
    </main>
  );
}
