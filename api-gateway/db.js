const fs = require('node:fs');
const path = require('node:path');
const { DatabaseSync } = require('node:sqlite');

const DATA_DIR = path.join(__dirname, 'data');
fs.mkdirSync(DATA_DIR, { recursive: true });

const DB_PATH = path.join(DATA_DIR, 'retinaguard.db');
const db = new DatabaseSync(DB_PATH);

db.exec(`
  PRAGMA foreign_keys = ON;

  CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_code TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    age INTEGER,
    diabetes_years REAL,
    clinic_name TEXT,
    access_pin TEXT NOT NULL DEFAULT '1234',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
  );

  CREATE TABLE IF NOT EXISTS screenings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    eye_label TEXT NOT NULL,
    file_name TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    severity_level INTEGER NOT NULL,
    confidence_score REAL NOT NULL,
    clinical_uncertainty REAL NOT NULL,
    predictive_entropy REAL,
    triage_level TEXT,
    triage_headline TEXT,
    triage_recommendation TEXT,
    class_probabilities_json TEXT,
    original_resized_base64 TEXT,
    heatmap_base64 TEXT,
    inference_ms REAL,
    review_status TEXT NOT NULL DEFAULT 'Pending Review',
    doctor_note TEXT NOT NULL DEFAULT '',
    follow_up_date TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
  );
`);

// Safe migration for existing SQLite databases created before review notes.
const existingCols = db.prepare('PRAGMA table_info(screenings)').all().map((c) => c.name);
if (!existingCols.includes('review_status')) {
  db.exec("ALTER TABLE screenings ADD COLUMN review_status TEXT NOT NULL DEFAULT 'Pending Review'");
}
if (!existingCols.includes('doctor_note')) {
  db.exec("ALTER TABLE screenings ADD COLUMN doctor_note TEXT NOT NULL DEFAULT ''");
}
if (!existingCols.includes('follow_up_date')) {
  db.exec("ALTER TABLE screenings ADD COLUMN follow_up_date TEXT NOT NULL DEFAULT ''");
}

const existingPatientCols = db.prepare('PRAGMA table_info(patients)').all().map((c) => c.name);
if (!existingPatientCols.includes('access_pin')) {
  db.exec("ALTER TABLE patients ADD COLUMN access_pin TEXT NOT NULL DEFAULT '1234'");
}

// Seed initial sample patient profiles when database is created fresh.
const countRow = db.prepare('SELECT COUNT(*) AS count FROM patients').get();
if (countRow.count === 0) {
  const seedStmt = db.prepare(`
    INSERT INTO patients (patient_code, name, age, diabetes_years, clinic_name)
    VALUES (?, ?, ?, ?, ?)
  `);
  seedStmt.run('PT-2026-001', 'Ramesh Verma', 54, 8, 'Primary Care Screening Camp');
  seedStmt.run('PT-2026-002', 'Sunita Devi', 61, 12, 'District Diabetes Clinic');
  seedStmt.run('PT-2026-003', 'Arjun Mehta', 64, 16, 'City Retina Center');
  seedStmt.run('PT-2026-004', 'Priya Nair', 49, 6, 'Metro Diabetes Clinic');
  seedStmt.run('PT-2026-005', 'Kavita Sharma', 57, 11, 'Primary Care Screening Camp');
  seedStmt.run('PT-2026-006', 'Devendra Rao', 52, 9, 'Community Eye Camp');
}

function listPatients() {
  return db.prepare(`
    SELECT
      p.id,
      p.patient_code,
      p.name,
      p.age,
      p.diabetes_years,
      p.clinic_name,
      p.created_at,
      COUNT(s.id) AS total_scans,
      (
        SELECT s2.predicted_label
        FROM screenings s2
        WHERE s2.patient_id = p.id
        ORDER BY s2.id DESC
        LIMIT 1
      ) AS latest_prediction,
      (
        SELECT s2.severity_level
        FROM screenings s2
        WHERE s2.patient_id = p.id
        ORDER BY s2.id DESC
        LIMIT 1
      ) AS latest_severity,
      (
        SELECT s2.created_at
        FROM screenings s2
        WHERE s2.patient_id = p.id
        ORDER BY s2.id DESC
        LIMIT 1
      ) AS last_visit_at,
      (
        SELECT s2.review_status
        FROM screenings s2
        WHERE s2.patient_id = p.id
        ORDER BY s2.id DESC
        LIMIT 1
      ) AS latest_review_status
    FROM patients p
    LEFT JOIN screenings s ON s.patient_id = p.id
    GROUP BY p.id
    ORDER BY p.id ASC
  `).all();
}

function getPatientById(id) {
  return db.prepare(
    'SELECT id, patient_code, name, age, diabetes_years, clinic_name, created_at FROM patients WHERE id = ?'
  ).get(id);
}

function authenticatePatient(patientCode, pin) {
  const row = db.prepare(
    'SELECT id, patient_code, name, age, diabetes_years, clinic_name, access_pin, created_at FROM patients WHERE UPPER(patient_code) = UPPER(?)'
  ).get(String(patientCode || '').trim());
  if (!row) return null;
  if (String(row.access_pin || '1234') !== String(pin || '').trim()) {
    return null;
  }
  const { access_pin, ...safePatient } = row;
  return safePatient;
}

function createPatient({ patient_code, name, age, diabetes_years, clinic_name, access_pin }) {
  const stmt = db.prepare(`
    INSERT INTO patients (patient_code, name, age, diabetes_years, clinic_name, access_pin)
    VALUES (?, ?, ?, ?, ?, ?)
  `);
  const result = stmt.run(
    patient_code.trim(),
    name.trim(),
    age !== undefined && age !== '' ? Number(age) : null,
    diabetes_years !== undefined && diabetes_years !== '' ? Number(diabetes_years) : null,
    clinic_name ? clinic_name.trim() : null,
    access_pin && String(access_pin).trim() ? String(access_pin).trim() : '1234'
  );
  return getPatientById(Number(result.lastInsertRowid));
}

function saveScreening({ patient_id, eye_label, file_name, aiData }) {
  const stmt = db.prepare(`
    INSERT INTO screenings (
      patient_id,
      eye_label,
      file_name,
      predicted_label,
      severity_level,
      confidence_score,
      clinical_uncertainty,
      predictive_entropy,
      triage_level,
      triage_headline,
      triage_recommendation,
      class_probabilities_json,
      original_resized_base64,
      heatmap_base64,
      inference_ms
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  const result = stmt.run(
    Number(patient_id),
    eye_label || 'Single Scan',
    file_name || 'fundus_scan.jpg',
    aiData.predictions,
    Number(aiData.severity_level),
    Number(aiData.confidence_score),
    Number(aiData.clinical_uncertainty),
    aiData.predictive_entropy !== undefined ? Number(aiData.predictive_entropy) : null,
    aiData.triage?.level ?? null,
    aiData.triage?.headline ?? null,
    aiData.triage?.recommendation ?? null,
    aiData.class_probabilities ? JSON.stringify(aiData.class_probabilities) : null,
    aiData.original_resized_base64 ?? null,
    aiData.heatmap_base64 ?? null,
    aiData.telemetry?.inference_ms ?? null
  );

  return getScreeningById(Number(result.lastInsertRowid));
}

function formatScreeningRow(row) {
  if (!row) return null;
  return {
    id: row.id,
    patient_id: row.patient_id,
    eye_label: row.eye_label,
    file_name: row.file_name,
    predictions: row.predicted_label,
    severity_level: row.severity_level,
    confidence_score: row.confidence_score,
    clinical_uncertainty: row.clinical_uncertainty,
    predictive_entropy: row.predictive_entropy,
    triage: row.triage_level
      ? {
          level: row.triage_level,
          headline: row.triage_headline,
          recommendation: row.triage_recommendation,
        }
      : undefined,
    class_probabilities: row.class_probabilities_json
      ? JSON.parse(row.class_probabilities_json)
      : undefined,
    original_resized_base64: row.original_resized_base64,
    heatmap_base64: row.heatmap_base64,
    inference_ms: row.inference_ms,
    review_status: row.review_status || 'Pending Review',
    doctor_note: row.doctor_note || '',
    follow_up_date: row.follow_up_date || '',
    created_at: row.created_at,
  };
}

function getScreeningById(id) {
  const row = db.prepare('SELECT * FROM screenings WHERE id = ?').get(id);
  return formatScreeningRow(row);
}

function listScreeningsByPatient(patientId) {
  const rows = db
    .prepare('SELECT * FROM screenings WHERE patient_id = ? ORDER BY id ASC')
    .all(Number(patientId));
  return rows.map(formatScreeningRow);
}

function deleteScreening(id) {
  const res = db.prepare('DELETE FROM screenings WHERE id = ?').run(Number(id));
  return res.changes > 0;
}

function updateScreeningReview(id, { review_status, doctor_note, follow_up_date }) {
  const existing = getScreeningById(Number(id));
  if (!existing) return null;
  const nextStatus = review_status !== undefined ? String(review_status).trim() : existing.review_status;
  const nextNote = doctor_note !== undefined ? String(doctor_note).trim() : existing.doctor_note;
  const nextFollowUp = follow_up_date !== undefined ? String(follow_up_date).trim() : existing.follow_up_date;
  db.prepare('UPDATE screenings SET review_status = ?, doctor_note = ?, follow_up_date = ? WHERE id = ?').run(
    nextStatus || 'Pending Review',
    nextNote,
    nextFollowUp,
    Number(id)
  );
  return getScreeningById(Number(id));
}

function getClinicStats() {
  const totalPatients = db.prepare('SELECT COUNT(*) AS c FROM patients').get().c;
  const totalScreenings = db.prepare('SELECT COUNT(*) AS c FROM screenings').get().c;
  const referableAlerts = db.prepare(`
    SELECT COUNT(*) AS c FROM patients p
    WHERE (
      SELECT s.severity_level FROM screenings s
      WHERE s.patient_id = p.id
      ORDER BY s.id DESC LIMIT 1
    ) >= 2
  `).get().c;
  const pendingReviews = db.prepare(`
    SELECT COUNT(*) AS c FROM patients p
    WHERE (
      SELECT s.review_status FROM screenings s
      WHERE s.patient_id = p.id
      ORDER BY s.id DESC LIMIT 1
    ) = 'Pending Review'
  `).get().c;
  return {
    total_patients: totalPatients,
    total_screenings: totalScreenings,
    referable_alerts: referableAlerts,
    pending_reviews: pendingReviews,
  };
}

module.exports = {
  listPatients,
  getPatientById,
  authenticatePatient,
  createPatient,
  saveScreening,
  listScreeningsByPatient,
  deleteScreening,
  updateScreeningReview,
  getClinicStats,
};
