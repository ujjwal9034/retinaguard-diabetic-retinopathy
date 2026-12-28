export interface ClassProbability {
  label: string;
  severity_level: number;
  mean_confidence: number;
  uncertainty: number;
}

export interface TriageInfo {
  level: "routine" | "review" | "urgent";
  headline: string;
  recommendation: string;
}

export interface InferenceTelemetry {
  model_name: string;
  mc_passes: number;
  input_resolution: string;
  gradcam_target_layer: string;
  device: string;
  inference_ms: number;
}

export interface ImageQualityInfo {
  valid_fundus: boolean;
  status: "Optimal" | "Suboptimal";
  blur_score: number;
  mean_brightness: number;
  warm_fundus_ratio: number;
  resolution: string;
  warnings: string[];
}

export interface DiagnosisResult {
  predictions: string;
  severity_level: number;
  confidence_score: number;
  cumulative_stage_confidence?: number;
  escalated_from_split?: boolean;
  clinical_uncertainty: number;
  predictive_entropy?: number;
  class_probabilities?: ClassProbability[];
  triage?: TriageInfo;
  image_quality?: ImageQualityInfo;
  original_resized_base64?: string;
  bengraham_base64?: string;
  heatmap_base64: string;
  telemetry?: InferenceTelemetry;
  saved_screening_id?: number | null;
}

export interface PatientProfile {
  id: number;
  patient_code: string;
  name: string;
  age: number | null;
  diabetes_years: number | null;
  clinic_name: string | null;
  created_at: string;
  total_scans?: number;
  latest_prediction?: string | null;
  latest_severity?: number | null;
  last_visit_at?: string | null;
  latest_review_status?: string | null;
}

export type AuthSession =
  | {
      role: "doctor";
      token: string;
      user: { name: string; clinic: string };
    }
  | {
      role: "patient";
      token: string;
      patient: PatientProfile;
    };

export interface StoredScreening {
  id: number;
  patient_id: number;
  eye_label: string;
  file_name: string;
  predictions: string;
  severity_level: number;
  confidence_score: number;
  clinical_uncertainty: number;
  predictive_entropy: number | null;
  triage?: TriageInfo;
  class_probabilities?: ClassProbability[];
  original_resized_base64: string | null;
  heatmap_base64: string | null;
  inference_ms: number | null;
  review_status?: "Pending Review" | "Confirmed" | "Referred to Specialist" | "Retest Advised";
  doctor_note?: string;
  follow_up_date?: string;
  created_at: string;
}

export interface ClinicStats {
  total_patients: number;
  total_screenings: number;
  referable_alerts: number;
  pending_reviews: number;
}

export interface EyeScanState {
  file: File | null;
  previewUrl: string | null;
  result: DiagnosisResult | null;
  loading: boolean;
  error: string | null;
}

export interface PatientContext {
  patientId: string;
  age: string;
  diabetesYears: string;
  clinicName: string;
}

export interface HealthResponse {
  gateway: string;
  database?: string;
  ai_service: {
    status: string;
    model_name?: string;
    weights_file?: string;
    total_parameters?: number;
    classes?: string[];
    mc_passes?: number;
    input_resolution?: string;
    gradcam_target_layer?: string;
    device?: string;
    error?: string;
  };
}

export interface ScanHistoryItem {
  id: string;
  timestamp: string;
  eyeLabel: "Single Scan" | "Right Eye (OD)" | "Left Eye (OS)";
  fileName: string;
  patientId: string;
  result: DiagnosisResult;
}

export const SEVERITY_META: Record<
  number,
  { badge: string; bar: string; clinicalNote: string }
> = {
  0: {
    badge: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
    bar: "bg-emerald-500",
    clinicalNote: "Healthy eye; no visible diabetic damage spots.",
  },
  1: {
    badge: "bg-sky-500/15 text-sky-400 border-sky-500/30",
    bar: "bg-sky-500",
    clinicalNote: "Very early tiny spots; regular yearly monitoring.",
  },
  2: {
    badge: "bg-amber-500/15 text-amber-400 border-amber-500/30",
    bar: "bg-amber-500",
    clinicalNote: "Moderate signs seen; eye doctor checkup recommended.",
  },
  3: {
    badge: "bg-orange-500/15 text-orange-400 border-orange-500/30",
    bar: "bg-orange-500",
    clinicalNote: "Many damaged blood vessels; needs quick doctor care.",
  },
  4: {
    badge: "bg-rose-500/15 text-rose-400 border-rose-500/30",
    bar: "bg-rose-500",
    clinicalNote: "Advanced stage risk; urgent eye specialist visit needed.",
  },
};

export const TRIAGE_STYLES: Record<
  TriageInfo["level"],
  { container: string; pill: string; label: string }
> = {
  routine: {
    container: "bg-emerald-500/10 border-emerald-500/30 text-emerald-200",
    pill: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    label: "LOW RISK",
  },
  review: {
    container: "bg-amber-500/10 border-amber-500/30 text-amber-200",
    pill: "bg-amber-500/20 text-amber-300 border-amber-500/40",
    label: "DOCTOR REVIEW",
  },
  urgent: {
    container: "bg-rose-500/10 border-rose-500/30 text-rose-200",
    pill: "bg-rose-500/20 text-rose-300 border-rose-500/40",
    label: "URGENT CHECKUP",
  },
};
