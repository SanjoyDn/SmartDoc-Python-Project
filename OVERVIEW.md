# SmatDoc: Smart Healthcare Documentation System — Complete Overview

Version: 0.1.0

1. TL;DR (Executive Summary)
SmatDoc converts free-text clinical notes into structured, professional medical documentation. It provides:
- FastAPI backend exposing endpoints for cleaning, classification, NER, summarization, and structured note generation
- Static MVP frontend to input notes and view structured outputs
- Scripts and scaffolding for dataset preparation and model training (specialty classifier and medical NER)

Why it matters: Clinicians spend significant time documenting. SmatDoc accelerates high-quality medical documentation while keeping PHI off the server by default (demo mode), with a roadmap to production-grade privacy/security.

2. Who This Overview Is For
- Executives/Product: Value proposition, demo, milestones, and risks
- Engineering/ML: Architecture, APIs, data/model plan, DevX
- Compliance/Security: Data handling, privacy posture, and next steps

3. Problem & Opportunity
- Problem: Free-text notes are inconsistent, time-intensive, and error-prone. Extracting structured data (diagnoses, meds, vitals) is critical for billing, analytics, and care continuity.
- Opportunity: Use shallow NLP today and progressively integrate transformer models for accurate entity extraction, summarization, and specialty-aware structuring.

4. Solution & Capabilities (Current vs Future)
Current (stubbed, working E2E flow)
- Cleaning and abbreviation expansion
- Heuristic specialty classification (keyword-based)
- Regex/list-based NER baseline
- Simple extractive summary
- Template-based structured note generation

Future (Roadmap)
- Transformer-based summarization (T5/BART-small)
- Specialty classifier and token classification NER (Bio/ClinicalBERT)
- Specialty-specific templates and formatting rules
- Confidence scoring, quality metrics, and production hardening

5. Live Demo (5–7 minutes)
Environment: macOS, Python 3.10+, FastAPI, Uvicorn

Backend:
- cd python-project/backend
- python3 -m venv .venv
- . .venv/bin/activate
- pip install -U pip
- pip install -r requirements.txt
- .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Sanity check:
- curl http://localhost:8000/health

Core endpoints (example payload):
- curl -X POST http://localhost:8000/classify -H 'Content-Type: application/json' -d '{"raw_text":"pt with chest pain","doctor_id":"DR_1","patient_id":"PT_1"}'
- curl -X POST http://localhost:8000/ner -H 'Content-Type: application/json' -d '{"raw_text":"chest pain, started aspirin","doctor_id":"DR_1","patient_id":"PT_1"}'
- curl -X POST http://localhost:8000/process-note -H 'Content-Type: application/json' -d '{"raw_text":"45-year-old male with chest pain. BP 140/90. Hx HTN on lisinopril.","doctor_id":"DR_1","patient_id":"PT_1","specialty_hint":"cardiology"}'

Frontend:
- Open python-project/frontend/static/index.html in a browser
- Set backend base URL to http://localhost:8000 (default MVP assumes same origin or permissive CORS)
- Enter sample note → Generate Medical Note → Show structured note, entities, and summary

Presenter Tips:
- Start with a 1-sentence value prop
- Run health check to show readiness
- Walk through one end-to-end note
- Show entities and structured template
- Mention privacy posture (no PHI persistence in demo)

Root-Cause Analysis (by Keyword) — Demo
- In the UI: paste or type a transcript, optionally highlight a phrase in the transcript area, then click Analyze in the Root-Cause Analysis section. If the keyword box is empty, the UI auto-picks a salient phrase from the transcript. The backend filters MTSamples rows that contain the keyword and returns root causes, suggestions, label stats, and examples.
- Via API (cURL):
  curl -X POST http://localhost:8000/api/rootcause/keyword \
       -H 'Content-Type: application/json' \
       -d '{"keyword":"chest pain"}'
- Full HTML report (script):
  python python-project/scripts/generate_rootcause_report.py --data-path python-project/data/mtsamples.csv --out-dir python-project/reports
  Then open the generated reports/rootcause_report_YYYYMMDD_HHMMSS.html

6. System Architecture
Topology:
Frontend (Static HTML/Tailwind) <—HTTP—> Backend (FastAPI)
                               <—I/O—> Data & Models (local filesystem)

High-level data flow:
1) User enters text in frontend
2) Frontend calls /process-note and /classify
3) Backend pipeline: clean → classify → NER → summarize → structure
4) Response rendered to UI (structured note + entities + summary)

ASCII Diagram:
+-----------------------------+
|        Frontend (UI)       |
|  - Static HTML/Tailwind    |
|  - LocalStorage drafts     |
+-------------+--------------+
              |
              | HTTP (JSON)
              v
+-----------------------------+
|         FastAPI API         |
|  - /health /classify /ner   |
|  - /process-note            |
|  - NLP Pipeline Orchestrator|
+-------------+---------------+
              |
              | Model I/O, Files
              v
+-----------------------------+
|     Data & Models Store     |
|  - Kaggle dataset           |
|  - Trained weights (future) |
|  - Scripts & artifacts      |
+-----------------------------+

7. Components & Responsibilities
- Frontend (MVP)
  - Static page with text editor, patient metadata, templates, draft save, and results
- Backend (FastAPI)
  - Exposes endpoints and orchestrates the NLP pipeline
  - Future: model loading service, caching, OpenAPI examples
- NLP Engine (Pipeline)
  - Cleaning, abbreviation expansion, sentence segmentation
  - Specialty classification, NER, summarization, template-based structuring
- Deep Learning (Planned)
  - Specialty classifier (Bio/ClinicalBERT or LSTM+Attention)
  - Token classification NER with BIO tagging
- Data/Scripts
  - Kaggle ingestion, dataset preparation, training scripts, EDA/evaluation notebooks

8. APIs at a Glance
- GET /health
  - Response: {"status":"ok","service":"SmatDoc API","version":"0.1.0","time":"..."}

- POST /classify
  - Request: { raw_text, doctor_id, patient_id, specialty_hint? }
  - Response: { specialty: { prediction, confidence }, entities: null }

- POST /ner
  - Request: same as classify
  - Response: { entities: [{ text, type, start_pos, end_pos, confidence }], specialty: {..} }

- POST /process-note
  - Request: same schema
  - Response:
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

9. Current State vs Future State
Current:
- Heuristic classification and regex/list NER
- Simple extractive summary
- Working MVP UI
- Local dataset scaffolding

Future Upgrades:
- Transformer summarization (T5/BART small)
- Token classification NER and robust specialty classifier
- Specialty-aware templates and scoring
- CI, containerization, and hardened deployment

10. Roadmap & Milestones
Backend
- [ ] T5/BART-small summarization integration
- [ ] Model loading service + caching
- [ ] Pytest unit tests for pipeline and endpoints
- [ ] OpenAPI examples and response schemas per specialty

Models
- [ ] Dataset prep scripts (Kaggle)
- [ ] Notebooks: EDA, training, evaluation
- [ ] Export weights and integrate into FastAPI

Frontend
- [ ] Migrate to React/Next.js + Tailwind + shadcn/ui
- [ ] Note management dashboard (search/filter)
- [ ] PDF styling for professional output
- [ ] Error handling/loading states

Deployment
- [ ] Dockerize backend, add CI
- [ ] Deploy frontend (Vercel/Netlify) + secure backend (CORS/HTTPS)

11. Risks & Mitigations
- Model quality (F1/accuracy)
  - Mitigation: rigorous EDA, entity-balanced splits, error analysis loop
- PHI handling and compliance
  - Mitigation: no persistence by default; add auth, encryption, audit logs for prod
- Latency and cost
  - Mitigation: model selection (small checkpoints), caching, batch endpoints
- Domain drift across specialties
  - Mitigation: specialty-aware templates and per-specialty fine-tuning

12. Metrics & Success Criteria
- Specialty classifier accuracy: > 85%
- NER per-entity F1: ≥ 0.75
- Summarization ROUGE/BERTScore against clinical summaries
- E2E doc quality (Likert 1–5 by SMEs): ≥ 4.0
- Latency p95 < 1s per endpoint on CPU for MVP
- Demo stability (no crash, consistent outputs)

13. Security & Privacy Posture
- Demo: no PHI persisted server-side; LocalStorage in browser only
- Production (planned): authentication, role-based access, HTTPS, data-at-rest encryption, audit logs, retention policies, DLP checks

14. Team & Ownership
- UI: Shishir
- NLP Engine: Abhishek
- Deep Learning: Praveen

15. Developer Experience (DevX)
Local run:
- Backend setup: see Demo section
- Frontend: open frontend/static/index.html
- Sample cURL provided in README and above

Repo structure (abridged):
python-project/
  backend/
    app/
      main.py
      api/
      nlp/
      schemas/
      services/
      utils/
    requirements.txt
  frontend/
    static/
      index.html
  data/
  scripts/
  README.md

16. Dataset
- Source: https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions
- Option A (CLI): pip install kaggle; configure ~/.kaggle/kaggle.json; download/unzip into python-project/data
- Option B: manual download via UI

17. How to Present (Slide-by-Slide Outline)
Slide 1 — Title & Value Prop
- “SmatDoc: Turn free-text clinical notes into structured medical documentation.”
- Who we are, what this enables

Slide 2 — Problem & Opportunity
- Documentation burden, inconsistency, data extraction needs

Slide 3 — Solution Overview
- Capabilities: classification, NER, summarization, structuring

Slide 4 — Architecture (Today)
- Frontend ↔ FastAPI ↔ Data/Models; pipeline steps

Slide 5 — Demo Flow
- 3-step live run; sample input → output; privacy note

Slide 6 — APIs at a Glance
- /classify, /ner, /process-note (schemas abridged)

Slide 7 — Roadmap
- Backend, Models, Frontend, Deployment milestones

Slide 8 — Metrics & Success Criteria
- Accuracy/F1, quality, latency, demo stability

Slide 9 — Security & Privacy
- Demo posture vs production posture

Slide 10 — Risks & Mitigations
- Top 3 risks and clear mitigations

Slide 11 — Team & Next Steps
- Owners, asks, timelines

18. 1-Page Narrative (Talk Track Template)
- Context: Today, clinicians spend X% of time documenting. Errors impact billing and care.
- Vision: SmatDoc augments clinicians with structured notes generated from free text.
- What exists now: A working MVP that cleans text, heuristically classifies, extracts entities, summarizes, and produces structured notes, with a static UI and FastAPI backend.
- What’s next: Swap heuristics for transformer models, add caching, tests, and examples; ship a Dockerized backend and a more robust UI.
- Why now: Maturing clinical NLP, lightweight models make CPU inference feasible, clear ROI.
- Success: High-quality notes (SME rating ≥ 4.0), NER F1 ≥ 0.75, classifier accuracy > 85%, low latency, secure-by-default path to production.

19. Presenter Notes (Operational Tips)
- Timebox: 10 minutes total (5 demo + 5 slides)
- Have cURL and UI both ready; keep example payloads short
- If the model isn’t integrated yet, emphasize the pluggable design and show where it will load
- Keep a backup: pre-recorded GIF or screenshots of responses

Appendix A — Sample Requests/Responses
(Classify)
Request: {"raw_text":"pt with chest pain","doctor_id":"DR_1","patient_id":"PT_1"}
Response: {"specialty":{"prediction":"Cardiology","confidence":0.94},"entities":null}

(NER)
Request: {"raw_text":"chest pain, started aspirin","doctor_id":"DR_1","patient_id":"PT_1"}
Response: {"specialty":{"prediction":"Unknown","confidence":0.0},"entities":[{"text":"chest pain","type":"SYMPTOM","start_pos":12,"end_pos":22,"confidence":0.96}]}

(Process Note)
Request: {"raw_text":"45-year-old male with chest pain. BP 140/90. Hx HTN on lisinopril.","doctor_id":"DR_1","patient_id":"PT_1","specialty_hint":"cardiology"}
Response: { "structured_note": {...}, "summary":"...", "entities":[...], "specialty":"Cardiology" }

Appendix B — References
- README.md (this repo)
- Kaggle medical transcriptions dataset
- Hugging Face transformers (T5/BART, Bio/ClinicalBERT)
