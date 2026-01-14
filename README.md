SmatDoc - Smart Healthcare Documentation System

Overview
SmatDoc helps doctors convert free-text visit notes into structured, professional medical documentation. This repo includes:
- Backend: FastAPI service exposing endpoints for cleaning, classification, entity extraction, summarization, and structured note generation
- Frontend: Static MVP UI (HTML/Tailwind) to input notes and view results
- Data/Models: Placeholders for Kaggle ingestion, specialty classifier, and NER model training/inference

Architecture
UI (Shishir)
- Text input, patient info
- Trigger processing, show results
- Note management, settings, help

NLP Engine (Abhishek)
- Cleaning/abbreviation expansion
- Summarization
- Structuring via templates + entities
- Integration: wraps ML outputs

Deep Learning (Praveen)
- Specialty classification
- Medical NER (symptoms, diagnoses, meds, etc.)

Backend (FastAPI) <-> Frontend (Static) <-> Data/Models

Project Structure
python-project/
  backend/
    app/
      main.py                # FastAPI app with endpoints and stubbed pipeline
      api/                   # reserved for modular routers
      nlp/                   # reserved for pipeline components
      schemas/               # reserved for Pydantic models
      services/              # reserved for model loading/inference
      utils/                 # utilities
    requirements.txt
  frontend/
    static/
      index.html             # Static MVP UI
  data/                      # dataset storage (Kaggle)
  scripts/                   # future: dataset ingestion, training
  README.md                  # this file

Backend: Run Locally (macOS)
1) Create venv, install deps, run dev server:
   cd python-project/backend
   python3 -m venv .venv
   . .venv/bin/activate
   pip install -U pip
   pip install -r requirements.txt
   .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

2) Test endpoints:
   curl http://localhost:8000/health
   curl -X POST http://localhost:8000/classify -H 'Content-Type: application/json' -d '{"raw_text":"pt with chest pain","doctor_id":"DR_1","patient_id":"PT_1"}'
   curl -X POST http://localhost:8000/ner -H 'Content-Type: application/json' -d '{"raw_text":"chest pain, started aspirin","doctor_id":"DR_1","patient_id":"PT_1"}'
   curl -X POST http://localhost:8000/process-note -H 'Content-Type: application/json' -d '{"raw_text":"45-year-old male with chest pain. BP 140/90. Hx HTN on lisinopril.","doctor_id":"DR_1","patient_id":"PT_1","specialty_hint":"cardiology"}'

Endpoints and Schemas
- GET /health
  Response: {"status":"ok","service":"SmatDoc API","version":"0.1.0","time":"..."}

- POST /classify
  Request:
  {
    "raw_text": "The typed text here...",
    "doctor_id": "DR_001",
    "patient_id": "PT_12345",
    "specialty_hint": "cardiology"
  }
  Response:
  {
    "specialty": { "prediction": "Cardiology", "confidence": 0.94 },
    "entities": null
  }

- POST /ner
  Request: same as classify
  Response:
  {
    "specialty": { "prediction": "Unknown", "confidence": 0.0 },
    "entities": [
      { "text":"chest pain","type":"SYMPTOM","start_pos":12,"end_pos":22,"confidence":0.96 }
    ]
  }

- POST /process-note
  Request: same input schema
  Response:
  {
    "structured_note": {
      "chief_complaint": "...",
      "history_present_illness": "...",
      "past_medical_history": "...",
      "medications": ["..."]
    },
    "summary": "Brief summary...",
    "entities": [...],
    "specialty": "Cardiology"
  }

Frontend: Static MVP
- File: python-project/frontend/static/index.html
- Open in browser and point to backend running at http://localhost:8000
- Features:
  - Text editor with char counter
  - Patient info: ID, specialty (auto-detect or dropdown), date/time
  - Templates: New consultation, Follow-up, ED visit
  - Save draft (localStorage), Clear
  - Generate Medical Note (calls /process-note and /classify in parallel)
  - Results: Structured note, extracted info cards (diagnoses/meds/symptoms), summary
  - Copy/Print/Export PDF (use browser print-to-PDF)
  - Recent notes (localStorage, last 10)
  - Settings: default specialty, dark mode toggle
  - Shortcuts: Ctrl/Cmd+Enter (Generate), Ctrl/Cmd+S (Save Draft)

Dataset (Kaggle)
Source: https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions

Option A: Use Kaggle CLI (requires API token)
- Install: pip install kaggle
- Place kaggle.json in ~/.kaggle/ with proper permissions (chmod 600 ~/.kaggle/kaggle.json)
- Download:
  mkdir -p python-project/data
  kaggle datasets download -d tboyle10/medicaltranscriptions -p python-project/data -o
- Unzip the dataset file(s) into python-project/data

Option B: Manual download
- Download from the Kaggle UI and place files under python-project/data

Deep Learning Models (Planned)
- Specialty Classification:
  - Approach: BioBERT/ClinicalBERT fine-tuning or LSTM+Attention
  - Target: > 85% accuracy
  - Deliverables: training notebook, saved model weights, FastAPI service integration

- Medical NER:
  - Approach: BERT token classification with BIO tagging or BiLSTM-CRF
  - Entities: SYMPTOM, DIAGNOSIS, MEDICATION, PROCEDURE, BODY_PART, MEASUREMENT
  - Target: F1 >= 0.75 per entity
  - Deliverables: training notebook, saved model weights, FastAPI service integration

NLP Pipeline (Current vs Future)
Current (stubbed in app/main.py):
- Cleaning: filler removal, abbreviation expansion, basic sentence segmentation
- Heuristic specialty classification (keyword-based)
- Regex/list-based NER (baseline)
- Simple extractive summary (first ~50-75 words)
- Template-based structuring using entities

Future:
- Replace heuristics with real models (transformers via Hugging Face)
- Improve abbreviation dictionary and sentence segmentation
- Specialty-specific templates and formatting rules
- Confidence scoring and quality indicators

Development Roadmap
- Backend
  - [ ] Swap summary with T5/BART small model (Hugging Face)
  - [ ] Add model loading service and caching
  - [ ] Unit tests for pipeline and endpoints (pytest)
  - [ ] OpenAPI examples and response schemas per specialty

- Models
  - [ ] Data preparation scripts for Kaggle dataset
  - [ ] Notebooks: EDA, training, evaluation for classifier and NER
  - [ ] Export weights and integrate with FastAPI

- Frontend
  - [ ] Upgrade to React/Next.js + Tailwind + shadcn/ui
  - [ ] Note management dashboard: search/filter by date/patient/specialty
  - [ ] PDF styling for professional printing
  - [ ] Error handling and loading states improvements

- Deployment
  - [ ] Containerize backend (Dockerfile) and add CI
  - [ ] Deploy frontend (Vercel/Netlify) and secure backend (CORS/HTTPS)

Security & Privacy
- No PHI persisted in backend by default
- LocalStorage used only in the browser for demo
- Add authentication and data-at-rest policies for production

License
Educational/demonstration use. Ensure compliance with medical data handling policies for real deployments.
