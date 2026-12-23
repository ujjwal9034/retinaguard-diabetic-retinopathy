const crypto = require('node:crypto');
const express = require('express');
const multer = require('multer');
const axios = require('axios');
const FormData = require('form-data');
const db = require('./db');

const app = express();
const upload = multer({ storage: multer.memoryStorage() });   // Keep image in RAM

const cors = require('cors');
app.use(cors());
app.use(express.json());

const AI_SERVICE_URL = process.env.AI_SERVICE_URL || 'http://localhost:8000';
const DOCTOR_PASSCODE = process.env.DOCTOR_PASSCODE || 'doctor123';
const AUTH_SECRET = process.env.AUTH_SECRET || crypto.createHash('sha256').update(__dirname + '_retinaguard_hmac_v1').digest('hex');

function signToken(payload) {
    const body = Buffer.from(JSON.stringify({
        ...payload,
        exp: Date.now() + 12 * 60 * 60 * 1000,
    })).toString('base64url');
    const sig = crypto.createHmac('sha256', AUTH_SECRET).update(body).digest('base64url');
    return `${body}.${sig}`;
}

function verifyToken(token) {
    if (!token || typeof token !== 'string' || !token.includes('.')) return null;
    const [body, sig] = token.split('.');
    const expected = crypto.createHmac('sha256', AUTH_SECRET).update(body).digest('base64url');
    const sigBuf = Buffer.from(sig);
    const expBuf = Buffer.from(expected);
    if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
        return null;
    }
    try {
        const parsed = JSON.parse(Buffer.from(body, 'base64url').toString('utf8'));
        if (!parsed.exp || Date.now() > parsed.exp) return null;
        return parsed;
    } catch {
        return null;
    }
}

function requireAuth(req, res, next) {
    const authHeader = req.headers.authorization || '';
    const token = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
    const decoded = verifyToken(token);
    if (!decoded) {
        return res.status(401).json({ error: 'Authentication required. Please sign in.' });
    }
    req.auth = decoded;
    next();
}

function requireDoctor(req, res, next) {
    if (!req.auth || req.auth.role !== 'doctor') {
        return res.status(403).json({ error: 'Forbidden: Clinician authorization required.' });
    }
    next();
}

app.post('/api/auth/login', (req, res) => {
    const { role, passcode, patient_code, pin } = req.body || {};
    if (role === 'doctor') {
        if (String(passcode || '').trim() !== DOCTOR_PASSCODE) {
            return res.status(401).json({ error: 'Invalid clinician passcode.' });
        }
        const user = {
            name: 'Dr. Ophthalmologist (Clinic Lead)',
            clinic: 'RetinaGuard Screening Center',
        };
        return res.json({
            role: 'doctor',
            token: signToken({ role: 'doctor', name: user.name }),
            user,
        });
    }
    if (role === 'patient') {
        const patient = db.authenticatePatient(patient_code, pin);
        if (!patient) {
            return res.status(401).json({ error: 'Invalid Patient ID or Access PIN.' });
        }
        return res.json({
            role: 'patient',
            token: signToken({ role: 'patient', patient_id: patient.id, patient_code: patient.patient_code }),
            patient,
        });
    }
    return res.status(400).json({ error: 'Invalid login role specified.' });
});

app.get('/api/health', async (_req, res) => {
    try {
        const pythonResponse = await axios.get(`${AI_SERVICE_URL}/health`, {
            proxy: false,
            timeout: 3000,
        });
        res.json({
            gateway: 'ok',
            database: 'sqlite_ready',
            ai_service: pythonResponse.data,
        });
    } catch (error) {
        res.status(503).json({
            gateway: 'ok',
            database: 'sqlite_ready',
            ai_service: { status: 'unreachable', error: error.message },
        });
    }
});

app.get('/api/patients', requireAuth, requireDoctor, (req, res) => {
    try {
        let patients = db.listPatients();
        const q = String(req.query?.q || '').trim().toLowerCase();
        const filter = String(req.query?.filter || 'ALL').trim();
        if (q) {
            patients = patients.filter(
                (p) =>
                    p.name.toLowerCase().includes(q) ||
                    p.patient_code.toLowerCase().includes(q) ||
                    String(p.latest_prediction || '').toLowerCase().includes(q)
            );
        }
        if (filter === 'URGENT') {
            patients = patients.filter((p) => (p.latest_severity ?? -1) >= 2);
        } else if (filter === 'PENDING') {
            patients = patients.filter((p) => p.latest_review_status === 'Pending Review');
        }
        res.json({ patients, stats: db.getClinicStats() });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.post('/api/patients', requireAuth, requireDoctor, (req, res) => {
    try {
        const { patient_code, name, age, diabetes_years, clinic_name, access_pin } = req.body || {};
        if (!patient_code || !name) {
            return res.status(400).json({ error: 'patient_code and name are required.' });
        }
        const patient = db.createPatient({
            patient_code,
            name,
            age,
            diabetes_years,
            clinic_name,
            access_pin,
        });
        res.status(201).json({ patient });
    } catch (error) {
        if (error.message && error.message.includes('UNIQUE')) {
            return res.status(409).json({ error: 'A patient with this Patient ID already exists.' });
        }
        res.status(500).json({ error: error.message });
    }
});

app.get('/api/patients/:id/screenings', requireAuth, (req, res) => {
    try {
        const requestedId = Number(req.params.id);
        if (req.auth.role === 'patient' && Number(req.auth.patient_id) !== requestedId) {
            return res.status(403).json({ error: 'Forbidden: Patients can only access their own screening records.' });
        }
        const patient = db.getPatientById(requestedId);
        if (!patient) {
            return res.status(404).json({ error: 'Patient not found.' });
        }
        const screenings = db.listScreeningsByPatient(patient.id);
        res.json({ patient, screenings });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.delete('/api/screenings/:id', requireAuth, requireDoctor, (req, res) => {
    try {
        const deleted = db.deleteScreening(Number(req.params.id));
        if (!deleted) {
            return res.status(404).json({ error: 'Screening record not found.' });
        }
        res.json({ deleted: true });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.patch('/api/screenings/:id/review', requireAuth, requireDoctor, (req, res) => {
    try {
        const { review_status, doctor_note, follow_up_date } = req.body || {};
        const allowedStatuses = ['Pending Review', 'Confirmed', 'Referred to Specialist', 'Retest Advised'];
        if (review_status && !allowedStatuses.includes(review_status)) {
            return res.status(400).json({ error: 'Invalid review_status value.' });
        }
        const updated = db.updateScreeningReview(Number(req.params.id), {
            review_status,
            doctor_note,
            follow_up_date,
        });
        if (!updated) {
            return res.status(404).json({ error: 'Screening record not found.' });
        }
        res.json({ screening: updated });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.post('/api/diagnose', requireAuth, requireDoctor, upload.single('retina_image'), async (req, res) => {
    try {
        if(!req.file) {
            return res.status(400).json({ error: "No image file provided."});
        }
        // 1. Package the file buffer to send to Python
        const formData = new FormData();
        formData.append('image', req.file.buffer, {
            filename: req.file.originalname,
            contentType: req.file.mimetype,
        });

        // 2. Forward the image to my running FastAPI microservice
        const pythonResponse = await axios.post(`${AI_SERVICE_URL}/predict`, formData, {
            headers: formData.getHeaders(),
            proxy: false,
        });

        const aiData = pythonResponse.data;

        // 3. Optionally persist screening to the selected patient profile
        let savedScreening = null;
        const patientId = req.body?.patient_id;
        if (patientId) {
            const patient = db.getPatientById(Number(patientId));
            if (patient) {
                savedScreening = db.saveScreening({
                    patient_id: patient.id,
                    eye_label: req.body?.eye_label || 'Single Scan',
                    file_name: req.file.originalname || 'fundus_scan.jpg',
                    aiData,
                });
            }
        }

        // 4. Send the AI diagnosis, Base64 heatmap, and optional saved record back
        res.json({
            ...aiData,
            saved_screening_id: savedScreening ? savedScreening.id : null,
        });

    }
    catch (error) {
        if (error.response && error.response.status && error.response.status < 500) {
            const detail = error.response.data?.detail || error.response.data?.error || 'Image validation failed.';
            return res.status(error.response.status).json({ error: detail });
        }
        console.error("Microservice Error: ", error.message);
        res.status(500).json({ error: "Failed to communicate with AI Engine."});
    }
});

const port = Number(process.env.PORT || 3000);
app.listen(port, () => {
    console.log(`Express API Gateway listening to port ${port}`);
});
