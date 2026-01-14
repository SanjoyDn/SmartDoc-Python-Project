"""
Sma tDoc - Smart Healthcare Documentation System
FastAPI backend scaffolding with standard JSON I/O, stubbed NLP pipeline, classifier, and NER.
This provides immediately runnable endpoints with simple heuristic logic and a clean interface for future model integration.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any
from datetime import datetime
from pathlib import Path
import re
from app.utils.rootcause import analyze_keyword_rootcause

app = FastAPI(
    title="SmatDoc API",
    version="0.1.0",
    description="Smart Healthcare Documentation System - Backend API (demo scaffolding)"
)

# CORS for local frontend dev; tighten for production as needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # replace with actual domains in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Pydantic Schemas (Standard Data Format)
# =========================

class InputPayload(BaseModel):
    raw_text: str = Field(..., description="The typed text here...")
    doctor_id: str = Field(..., example="DR_001")
    patient_id: str = Field(..., example="PT_12345")
    specialty_hint: Optional[str] = Field(None, example="cardiology")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class SpecialtyPrediction(BaseModel):
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)

EntityType = Literal["SYMPTOM", "DIAGNOSIS", "MEDICATION", "PROCEDURE", "BODY_PART", "MEASUREMENT"]

class EntityItem(BaseModel):
    text: str
    type: EntityType
    start_pos: int
    end_pos: int
    confidence: float = Field(ge=0.0, le=1.0)

class StructuredNote(BaseModel):
    chief_complaint: Optional[str] = None
    history_present_illness: Optional[str] = None
    past_medical_history: Optional[str] = None
    medications: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    physical_examination: Optional[str] = None
    assessment: Optional[str] = None
    plan: Optional[str] = None

class FinalOutput(BaseModel):
    structured_note: StructuredNote
    summary: str
    entities: List[EntityItem]
    specialty: str
    recommended_department: Optional[str] = None

# For the model-results style response (used by /classify and /ner)
class ModelResults(BaseModel):
    specialty: SpecialtyPrediction
    entities: Optional[List[EntityItem]] = None

# Minimal I/O for AI Prediction Engine boundary (Part 2)
class SimpleTextPayload(BaseModel):
    text: str

class MinimalSpecialtyResponse(BaseModel):
    specialty: str


class RootCauseKeywordRequest(BaseModel):
    keyword: str = Field("", description="Keyword to search within transcript text (case-insensitive)")


# =========================
# Optional: Load trained specialty classifier (scikit-learn pipeline)
# =========================

try:
    import joblib  # type: ignore
except Exception:
    joblib = None  # type: ignore

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SPECIALTY_MODEL_PATH = _PROJECT_ROOT / "data" / "models" / "specialty_clf.joblib"
_specialty_clf = None

def get_specialty_clf():
    global _specialty_clf
    if _specialty_clf is None and joblib is not None and _SPECIALTY_MODEL_PATH.exists():
        try:
            _specialty_clf = joblib.load(_SPECIALTY_MODEL_PATH)
        except Exception:
            _specialty_clf = None
    return _specialty_clf

# =========================
# NLP Pipeline - Stubs (to be replaced by real models)
# =========================

ABBREVIATIONS = {
    r"\bpt\b": "patient",
    r"\bBP\b": "blood pressure",
    r"\bSOB\b": "shortness of breath",
    r"\bMI\b": "myocardial infarction",
    r"\bHx\b": "history",
    r"\bDx\b": "diagnosis",
    r"\bTx\b": "treatment",
    r"\bRx\b": "prescription",
    r"\bq\d+h\b": "every N hours",  # simple placeholder
}

FILLER_WORDS = [r"\bum\b", r"\buh\b", r"\blike\b", r"\byou know\b", r"\bokay\b"]

SPECIALTY_KEYWORDS: Dict[str, List[str]] = {
    "Cardiology": ["chest pain", "mi", "myocardial infarction", "ecg", "hypertension", "echo", "angioplasty", "stent"],
    "Orthopedics": ["fracture", "knee", "joint", "bone", "orthopedic", "sprain", "dislocation"],
    "Gastroenterology": ["abdomen", "abdominal", "liver", "stomach", "nausea", "vomiting", "diarrhea", "gi"],
    "Neurology": ["headache", "stroke", "seizure", "neurolog", "dizziness", "migraine", "weakness"],
    "General Medicine": ["fever", "cough", "fatigue", "infection", "bp", "diabetes", "hypertension"],
    "Surgery": ["surgery", "operative", "postoperative", "incision", "sutured", "appendectomy"],
    "Pediatrics": ["pediatric", "child", "infant", "newborn", "school", "immunization"],
}

SYMPTOMS = [
    "chest pain", "shortness of breath", "fever", "cough", "headache", "nausea", "vomiting", "dizziness", "fatigue",
    "palpitations", "back pain", "abdominal pain"
]
DIAGNOSES = [
    "hypertension", "type 2 diabetes", "diabetes", "pneumonia", "myocardial infarction", "mi",
    "asthma", "influenza", "stroke", "covid-19", "angina"
]
MEDICATIONS = [
    "aspirin", "lisinopril", "metformin", "atorvastatin", "ibuprofen", "paracetamol", "acetaminophen", "amoxicillin"
]
PROCEDURES = ["ecg", "x-ray", "blood test", "ct", "mri", "echocardiogram", "angiography"]
BODY_PARTS = ["heart", "lungs", "left knee", "right knee", "left arm", "right arm", "abdomen", "chest", "head"]

MEASUREMENT_PATTERNS = [
    r"\b(?:blood pressure|bp)\s*\d{2,3}/\d{2,3}\b",
    r"\btemperature\s*\d{2,3}(?:\.\d+)?\s*°?\s*[FfCc]\b",
    r"\bhr\s*\d{2,3}\b",  # heart rate
]

def clean_text(text: str) -> str:
    t = text.strip()
    # Remove filler words
    for fw in FILLER_WORDS:
        t = re.sub(rf"{fw}\s*", "", t, flags=re.IGNORECASE)
    # Standardize spaces
    t = re.sub(r"\s+", " ", t)
    # Expand abbreviations
    for pat, repl in ABBREVIATIONS.items():
        t = re.sub(pat, repl, t, flags=re.IGNORECASE)
    # Capitalize sentence starts
    sentences = segment_sentences(t)
    sentences = [s[:1].upper() + s[1:] if s else s for s in sentences]
    return " ".join(sentences)

def segment_sentences(text: str) -> List[str]:
    # Simple sentence splitter on punctuation, keep concise
    parts = re.split(r"(?<=[\.\!\?])\s+", text.strip())
    parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])

def summarize(text: str, target_min_words: int = 50, target_max_words: int = 75) -> str:
    sentences = segment_sentences(text)
    if not sentences:
        return ""
    words = []
    for s in sentences:
        words.extend(s.split())
        if len(words) >= target_min_words:
            break
    if len(words) > target_max_words:
        words = words[:target_max_words]
    return " ".join(words)

def classify_specialty(text: str, hint: Optional[str] = None) -> SpecialtyPrediction:
    # If a trained classifier exists, use it
    clf = get_specialty_clf()
    if clf is not None:
        try:
            pred = clf.predict([text])[0]
            conf = 0.0
            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba([text])[0]
                if proba is not None:
                    conf = float(max(proba))
            return SpecialtyPrediction(prediction=str(pred), confidence=round(conf, 2))
        except Exception:
            # Fall back to heuristics if inference fails
            pass

    # Heuristic fallback (keyword-based)
    tl = text.lower()
    scores = {spec: 0 for spec in SPECIALTY_KEYWORDS.keys()}
    for spec, kws in SPECIALTY_KEYWORDS.items():
        for kw in kws:
            if kw in tl:
                scores[spec] += 1
    if hint:
        for spec in scores:
            if hint.lower() in spec.lower():
                scores[spec] += 0.5
    best = max(scores.items(), key=lambda kv: kv[1])
    total = sum(scores.values()) or 1.0
    confidence = min(0.99, max(0.51, best[1] / total)) if best[1] > 0 else 0.55
    return SpecialtyPrediction(prediction=best[0], confidence=round(confidence, 2))

def map_specialty_to_department(specialty: str) -> str:
    s = specialty.lower()
    if "cardio" in s or "pulmon" in s or "cardiovascular" in s:
        return "Cardiology"
    if "orthopedic" in s or "orthopaedic" in s:
        return "Orthopedics"
    if "gastro" in s:
        return "Gastroenterology"
    if "neuro" in s:
        return "Neurology"
    if "pediatric" in s or "neonatal" in s:
        return "Pediatrics"
    if "surgery" in s or "neurosurgery" in s or "plastic" in s:
        return "Surgery"
    return "General Medicine"

def _find_all_ci(text: str, phrase: str) -> List[int]:
    # Case-insensitive all occurrences; return list of start indices
    starts = []
    tl = text.lower()
    pl = phrase.lower()
    idx = tl.find(pl)
    while idx != -1:
        starts.append(idx)
        idx = tl.find(pl, idx + 1)
    return starts

def extract_entities(text: str) -> List[EntityItem]:
    entities: List[EntityItem] = []
    tl = text.lower()

    # Phrase lists
    def add_phrase_list(phrases: List[str], etype: EntityType, conf: float = 0.9):
        for p in phrases:
            for start in _find_all_ci(text, p):
                entities.append(EntityItem(
                    text=text[start:start+len(p)],
                    type=etype,
                    start_pos=start,
                    end_pos=start+len(p),
                    confidence=conf
                ))

    add_phrase_list(SYMPTOMS, "SYMPTOM")
    add_phrase_list(DIAGNOSES, "DIAGNOSIS")
    add_phrase_list(MEDICATIONS, "MEDICATION")
    add_phrase_list(PROCEDURES, "PROCEDURE")
    add_phrase_list(BODY_PARTS, "BODY_PART")

    # Measurements via regex
    for mp in MEASUREMENT_PATTERNS:
        for m in re.finditer(mp, text, flags=re.IGNORECASE):
            entities.append(EntityItem(
                text=m.group(0),
                type="MEASUREMENT",
                start_pos=m.start(),
                end_pos=m.end(),
                confidence=0.88
            ))

    # Dosage patterns e.g., "lisinopril 10mg" or "metformin 500 mg"
    dosage_pat = r"\b([A-Za-z][A-Za-z\-]+)\s+(\d+(?:\.\d+)?)\s?(mg|mcg|g|ml)\b"
    for m in re.finditer(dosage_pat, text, flags=re.IGNORECASE):
        entities.append(EntityItem(
            text=m.group(0),
            type="MEDICATION",
            start_pos=m.start(),
            end_pos=m.end(),
            confidence=0.92
        ))

    # De-duplicate overlapping identical spans by preferring higher confidence
    uniq: Dict[tuple, EntityItem] = {}
    for e in entities:
        key = (e.start_pos, e.end_pos, e.type)
        if key not in uniq or e.confidence > uniq[key].confidence:
            uniq[key] = e
    return sorted(list(uniq.values()), key=lambda e: (e.start_pos, e.end_pos))

def generate_structured_note(text: str, ents: List[EntityItem]) -> StructuredNote:
    sentences = segment_sentences(text)
    cc = None
    # Chief complaint from first SYMPTOM if available
    for e in ents:
        if e.type == "SYMPTOM":
            cc = e.text
            break
    if not cc and sentences:
        cc = sentences[0].rstrip(".")
    # HPI: first 1-2 sentences
    hpi = " ".join(sentences[:2]) if sentences else None

    meds = [e.text for e in ents if e.type == "MEDICATION"]
    diags = [e.text for e in ents if e.type == "DIAGNOSIS"]

    pmh = ", ".join(sorted(set(diags))) if diags else None
    assessment = diags[0] if diags else None

    plan = None
    if assessment:
        plan = f"Initiate/continue management for {assessment}. Follow up as needed."
    elif meds:
        plan = "Continue current medications. Follow up as needed."
    else:
        plan = "Supportive care. Follow up as needed."

    return StructuredNote(
        chief_complaint=cc,
        history_present_illness=hpi,
        past_medical_history=pmh,
        medications=sorted(list(set(meds))),
        allergies=[],
        physical_examination=None,
        assessment=assessment,
        plan=plan
    )

# =========================
# API Endpoints
# =========================

@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "SmatDoc API", "version": "0.1.0", "time": datetime.utcnow().isoformat()}

@app.post("/classify", response_model=ModelResults)
def classify(payload: InputPayload) -> ModelResults:
    cleaned = clean_text(payload.raw_text)
    spec = classify_specialty(cleaned, payload.specialty_hint)
    return ModelResults(specialty=spec)

@app.post("/ner", response_model=ModelResults)
def ner(payload: InputPayload) -> ModelResults:
    cleaned = clean_text(payload.raw_text)
    ents = extract_entities(cleaned)
    return ModelResults(specialty=SpecialtyPrediction(prediction="Unknown", confidence=0.0), entities=ents)

# Part 2 boundary: minimal AI specialty endpoint
@app.post("/ai/specialty", response_model=MinimalSpecialtyResponse)
def ai_specialty(payload: SimpleTextPayload) -> MinimalSpecialtyResponse:
    cleaned = clean_text(payload.text)
    spec = classify_specialty(cleaned, None)
    return MinimalSpecialtyResponse(specialty=spec.prediction)


# Root-cause: keyword-filtered analysis from mtsamples.csv
@app.post("/api/rootcause/keyword")
def rootcause_keyword(payload: RootCauseKeywordRequest) -> Dict[str, Any]:
    try:
        result = analyze_keyword_rootcause(payload.keyword or "")
        return result
    except Exception as e:
        return {"error": str(e)}

@app.post("/process-note", response_model=FinalOutput)
def process_note(payload: InputPayload) -> FinalOutput:
    # 1) Clean
    cleaned = clean_text(payload.raw_text)
    # 2) Classify
    spec = classify_specialty(cleaned, payload.specialty_hint)
    # 3) NER
    ents = extract_entities(cleaned)
    # 4) Structure
    note = generate_structured_note(cleaned, ents)
    # 5) Summarize
    summary = summarize(cleaned)
    # 6) Department recommendation (backend decision layer)
    dept = map_specialty_to_department(spec.prediction)

    return FinalOutput(
        structured_note=note,
        summary=summary,
        entities=ents,
        specialty=spec.prediction,
        recommended_department=dept
    )


# For local dev: uvicorn app.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
