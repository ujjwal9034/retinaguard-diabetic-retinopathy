"use client";

import { useState } from "react";
import { AuthSession } from "../types/diagnosis";

interface AuthPortalProps {
  apiBase: string;
  onLogin: (session: AuthSession) => void;
}

export default function AuthPortal({ apiBase, onLogin }: AuthPortalProps) {
  const [activePortal, setActivePortal] = useState<"doctor" | "patient">("doctor");
  const [doctorPasscode, setDoctorPasscode] = useState("");
  const [patientCode, setPatientCode] = useState("");
  const [patientPin, setPatientPin] = useState("");
  const [doctorError, setDoctorError] = useState<string | null>(null);
  const [patientError, setPatientError] = useState<string | null>(null);
  const [loadingRole, setLoadingRole] = useState<"doctor" | "patient" | null>(
    null
  );
  const [showEvalHelp, setShowEvalHelp] = useState(false);

  const submitDoctor = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoadingRole("doctor");
    setDoctorError(null);
    try {
      const res = await fetch(`${apiBase}/api/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role: "doctor", passcode: doctorPasscode }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Doctor login failed.");
      onLogin({ role: "doctor", token: data.token, user: data.user });
    } catch (err) {
      setDoctorError(
        err instanceof Error ? err.message : "Unable to check password."
      );
    } finally {
      setLoadingRole(null);
    }
  };

  const submitPatient = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoadingRole("patient");
    setPatientError(null);
    try {
      const res = await fetch(`${apiBase}/api/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          role: "patient",
          patient_code: patientCode,
          pin: patientPin,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Patient login failed.");
      onLogin({ role: "patient", token: data.token, patient: data.patient });
    } catch (err) {
      setPatientError(
        err instanceof Error ? err.message : "Unable to verify Patient ID or PIN."
      );
    } finally {
      setLoadingRole(null);
    }
  };

  return (
    <section className="max-w-5xl mx-auto py-8 animate-page-enter">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        {/* Left Website Hero */}
        <div className="lg:col-span-6 space-y-5">
          <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            RetinaGuard AI • Early Eye Checkup Platform
          </span>
          <h2 className="text-3xl sm:text-4xl font-bold text-slate-100 leading-tight">
            Fast, Clear Diabetic Eye Screening &amp; Patient Tracking
          </h2>
          <p className="text-sm text-slate-400 leading-relaxed">
            Upload a retinal eye scan to check the 5 Diabetic Retinopathy stages in seconds, see exactly where the AI spotted signs on the eye, and keep every patient&apos;s past visit timeline safely organized.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2">
            {[
              { title: "5-Stage Detection", desc: "Trained on 5 global datasets" },
              { title: "AI Focus Heatmap", desc: "Highlights affected eye areas" },
              { title: "Private Records", desc: "Separate Doctor & Patient views" },
            ].map((feat) => (
              <div
                key={feat.title}
                className="card-hover bg-slate-900/90 border border-slate-800 rounded-xl p-3.5 space-y-1"
              >
                <p className="text-xs font-semibold text-slate-100">{feat.title}</p>
                <p className="text-[11px] text-slate-400">{feat.desc}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Right Modern Segmented Login Card */}
        <div className="lg:col-span-6 space-y-4">
          <div className="bg-slate-900/95 border border-slate-800 rounded-2xl p-6 space-y-5 shadow-sm">
            {/* Role Switcher Pill */}
            <div className="grid grid-cols-2 gap-1.5 bg-slate-950 p-1 rounded-xl border border-slate-800">
              <button
                type="button"
                onClick={() => setActivePortal("doctor")}
                className={`py-2 rounded-lg text-xs font-semibold transition ${
                  activePortal === "doctor"
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Doctor Login
              </button>
              <button
                type="button"
                onClick={() => setActivePortal("patient")}
                className={`py-2 rounded-lg text-xs font-semibold transition ${
                  activePortal === "patient"
                    ? "bg-emerald-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Patient Login
              </button>
            </div>

            {activePortal === "doctor" ? (
              <form onSubmit={submitDoctor} className="space-y-4 animate-page-enter">
                <div className="space-y-1">
                  <h3 className="text-lg font-bold text-slate-100">
                    Sign in to Doctor Dashboard
                  </h3>
                  <p className="text-xs text-slate-400">
                    Manage patients, scan eye photos, inspect AI heatmaps, and write follow-up notes.
                  </p>
                </div>

                <div className="space-y-1.5">
                  <label className="block text-xs text-slate-300 font-medium">
                    Doctor Password
                  </label>
                  <input
                    type="password"
                    required
                    placeholder="Enter doctor password"
                    value={doctorPasscode}
                    onChange={(e) => setDoctorPasscode(e.target.value)}
                    className="w-full px-3.5 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-slate-100 focus:outline-none focus:border-indigo-500"
                  />
                </div>

                {doctorError && (
                  <p className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
                    {doctorError}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={loadingRole === "doctor"}
                  className="w-full py-2.5 rounded-xl text-sm font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition"
                >
                  {loadingRole === "doctor" ? "Signing in..." : "Login as Doctor"}
                </button>
              </form>
            ) : (
              <form onSubmit={submitPatient} className="space-y-4 animate-page-enter">
                <div className="space-y-1">
                  <h3 className="text-lg font-bold text-slate-100">
                    View My Patient Reports
                  </h3>
                  <p className="text-xs text-slate-400">
                    Log in with your Patient ID and PIN to privately check your eye scan history and doctor notes.
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <label className="block text-xs text-slate-300 font-medium">
                      Patient ID
                    </label>
                    <input
                      type="text"
                      required
                      placeholder="PT-2026-001"
                      value={patientCode}
                      onChange={(e) => setPatientCode(e.target.value)}
                      className="w-full px-3.5 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-slate-100 font-mono focus:outline-none focus:border-emerald-500"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <label className="block text-xs text-slate-300 font-medium">
                      Access PIN
                    </label>
                    <input
                      type="password"
                      required
                      placeholder="4-digit PIN"
                      value={patientPin}
                      onChange={(e) => setPatientPin(e.target.value)}
                      className="w-full px-3.5 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-slate-100 font-mono focus:outline-none focus:border-emerald-500"
                    />
                  </div>
                </div>

                {patientError && (
                  <p className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
                    {patientError}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={loadingRole === "patient"}
                  className="w-full py-2.5 rounded-xl text-sm font-semibold bg-emerald-600 hover:bg-emerald-500 text-white transition"
                >
                  {loadingRole === "patient" ? "Checking..." : "Login as Patient"}
                </button>
              </form>
            )}
          </div>

          <div className="flex flex-col items-center gap-2">
            <button
              type="button"
              onClick={() => setShowEvalHelp((v) => !v)}
              className="text-[11px] text-slate-400 hover:text-indigo-400 transition underline decoration-dotted underline-offset-4"
            >
              {showEvalHelp ? "Hide Demo Credentials" : "Demo Login Help (?)"}
            </button>

            {showEvalHelp && (
              <div className="flex flex-wrap items-center justify-center gap-2.5 text-[11px] text-slate-400 bg-slate-900/60 border border-slate-800 rounded-xl px-4 py-2 animate-page-enter">
                <button
                  type="button"
                  onClick={() => {
                    setActivePortal("doctor");
                    setDoctorPasscode("doctor123");
                  }}
                  className="px-2.5 py-1 rounded bg-slate-900 border border-slate-800 hover:border-indigo-500/50 text-slate-300 transition"
                >
                  Fill Doctor (<code className="text-indigo-300">doctor123</code>)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setActivePortal("patient");
                    setPatientCode("PT-2026-001");
                    setPatientPin("1234");
                  }}
                  className="px-2.5 py-1 rounded bg-slate-900 border border-slate-800 hover:border-emerald-500/50 text-slate-300 transition"
                >
                  Fill Patient (<code className="text-emerald-300">PT-2026-001 / 1234</code>)
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
