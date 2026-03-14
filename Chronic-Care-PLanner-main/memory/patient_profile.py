"""
Patient Profile - Manages patient context, history, and preferences.
This is the "personalized memory" layer that makes RAG personal.
"""

import json
from datetime import datetime
from pathlib import Path


# ─── Default Patient Data ─────────────────────────────────────────────────────

DEFAULT_PROFILES = {
    "P001": {
        "id": "P001",
        "name": "Arjun Sharma",
        "age": 52,
        "gender": "Male",
        "conditions": ["Type 2 Diabetes", "Hypertension"],
        "medications": [
            {"name": "Metformin", "dose": "500mg", "frequency": "twice daily"},
            {"name": "Amlodipine", "dose": "5mg", "frequency": "once daily"},
        ],
        "allergies": ["Sulfa drugs"],
        "target_glucose_min": 80,
        "target_glucose_max": 130,
        "target_bp_systolic": 130,
        "target_bp_diastolic": 80,
        "lifestyle": {
            "diet": "Vegetarian, low carb",
            "exercise": "30 min walk, 4x/week",
            "occupation": "Software Engineer (sedentary)",
            "stress_level": "High",
        },
        "care_history": [
            {
                "date": "2024-12-15",
                "event": "Post-meal spike detected",
                "recommendation": "Reduce rice portion at dinner, 15min walk post-meal",
                "outcome": "Glucose improved by 18% over following week",
            },
            {
                "date": "2025-01-20",
                "event": "Consecutive high BP readings",
                "recommendation": "Reduce sodium intake, morning meditation added",
                "outcome": "BP reduced from 155/98 to 138/88",
            },
        ],
        "reflexion_notes": [],
    },
    "P002": {
        "id": "P002",
        "name": "Priya Mehta",
        "age": 45,
        "gender": "Female",
        "conditions": ["Type 1 Diabetes"],
        "medications": [
            {"name": "Insulin Glargine", "dose": "20 units", "frequency": "bedtime"},
            {"name": "Insulin Lispro", "dose": "correction scale", "frequency": "with meals"},
        ],
        "allergies": [],
        "target_glucose_min": 70,
        "target_glucose_max": 120,
        "target_bp_systolic": 120,
        "target_bp_diastolic": 75,
        "lifestyle": {
            "diet": "Balanced, carb counting",
            "exercise": "Yoga 3x/week, cycling on weekends",
            "occupation": "Teacher (moderate activity)",
            "stress_level": "Moderate",
        },
        "care_history": [],
        "reflexion_notes": [],
    },
    "P003": {
        "id": "P003",
        "name": "Rajesh Kumar",
        "age": 65,
        "gender": "Male",
        "conditions": ["Type 2 Diabetes", "Hypertension", "Chronic Kidney Disease Stage 3"],
        "medications": [
            {"name": "Insulin Glargine", "dose": "30 units", "frequency": "bedtime"},
            {"name": "Lisinopril", "dose": "20mg", "frequency": "once daily"},
            {"name": "Atorvastatin", "dose": "40mg", "frequency": "bedtime"},
        ],
        "allergies": ["Penicillin", "Ibuprofen"],
        "target_glucose_min": 90,
        "target_glucose_max": 150,
        "target_bp_systolic": 130,
        "target_bp_diastolic": 80,
        "lifestyle": {
            "diet": "Low protein, low sodium, diabetic diet",
            "exercise": "15 min gentle walk, 3x/week",
            "occupation": "Retired (low activity)",
            "stress_level": "Low",
        },
        "care_history": [
            {
                "date": "2025-02-10",
                "event": "Fasting glucose consistently above 160 mg/dL",
                "recommendation": "Titrate basal insulin from 25 to 30 units. Monitor fasting glucose daily",
                "outcome": "Fasting glucose dropped to 130-140 range within 2 weeks",
            },
        ],
        "reflexion_notes": ["[2025-02-20] Patient's kidney function requires careful medication dosing."],
    },
    "P004": {
        "id": "P004",
        "name": "Sneha Reddy",
        "age": 38,
        "gender": "Female",
        "conditions": ["Gestational Diabetes", "Mild Hypertension"],
        "medications": [
            {"name": "Insulin Aspart", "dose": "per sliding scale", "frequency": "with meals"},
            {"name": "Methyldopa", "dose": "250mg", "frequency": "twice daily"},
        ],
        "allergies": ["Latex"],
        "target_glucose_min": 70,
        "target_glucose_max": 110,
        "target_bp_systolic": 120,
        "target_bp_diastolic": 75,
        "lifestyle": {
            "diet": "Gestational diabetes meal plan, 6 small meals",
            "exercise": "Prenatal yoga 2x/week, daily 20 min walks",
            "occupation": "Marketing Manager (desk job)",
            "stress_level": "Moderate-High",
        },
        "care_history": [
            {
                "date": "2025-03-01",
                "event": "Post-meal glucose spike after lunch — 195 mg/dL",
                "recommendation": "Adjust lunch carb ratio, add 10-min walk after lunch",
                "outcome": "Pending - monitoring in progress",
            },
        ],
        "reflexion_notes": ["[2025-03-01] Pregnancy context critical — avoid unsafe medications."],
    },
}


# ─── Profile Manager ──────────────────────────────────────────────────────────

class PatientProfileManager:
    """
    Manages patient profiles with persistence.
    Loads from JSON file if available, falls back to defaults.
    """

    def __init__(self, storage_path: str = "data/patient_profiles.json"):
        self.storage_path = Path(storage_path)
        self.profiles = self._load_profiles()

    def _load_profiles(self) -> dict:
        if self.storage_path.exists():
            with open(self.storage_path) as f:
                return json.load(f)
        return DEFAULT_PROFILES.copy()

    def _save_profiles(self):
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.storage_path, "w") as f:
            json.dump(self.profiles, f, indent=2)

    def get_profile(self, patient_id: str) -> dict:
        return self.profiles.get(patient_id, {})

    def get_context_string(self, patient_id: str) -> str:
        """
        Returns a structured natural language summary of the patient.
        This gets injected into every LLM prompt as personalized context.
        """
        p = self.get_profile(patient_id)
        if not p:
            return "Unknown patient."

        meds = ", ".join([f"{m['name']} {m['dose']} {m['frequency']}" for m in p["medications"]])
        history_str = ""
        for h in p["care_history"][-3:]:  # Last 3 events
            history_str += f"\n  - [{h['date']}] {h['event']} → {h['recommendation']} → Result: {h['outcome']}"

        reflexion_str = ""
        for r in p["reflexion_notes"][-2:]:
            reflexion_str += f"\n  - {r}"

        return f"""
PATIENT PROFILE:
Name: {p['name']}, Age: {p['age']}, Gender: {p['gender']}
Conditions: {', '.join(p['conditions'])}
Medications: {meds}
Allergies: {', '.join(p['allergies']) if p['allergies'] else 'None'}
Glucose Target: {p['target_glucose_min']}-{p['target_glucose_max']} mg/dL
BP Target: <{p['target_bp_systolic']}/{p['target_bp_diastolic']} mmHg
Lifestyle: {p['lifestyle']['diet']}, {p['lifestyle']['exercise']}
Stress Level: {p['lifestyle']['stress_level']}
Occupation: {p['lifestyle']['occupation']}

RECENT CARE HISTORY:{history_str if history_str else ' No history yet.'}

AGENT SELF-IMPROVEMENT NOTES:{reflexion_str if reflexion_str else ' None yet.'}
"""

    def add_care_event(self, patient_id: str, event: str, recommendation: str):
        """Log a new care event."""
        if patient_id in self.profiles:
            self.profiles[patient_id]["care_history"].append({
                "date": datetime.now().strftime("%Y-%m-%d"),
                "event": event,
                "recommendation": recommendation,
                "outcome": "Pending - monitoring in progress",
            })
            self._save_profiles()

    def add_reflexion_note(self, patient_id: str, note: str):
        """Add an agent self-improvement note."""
        if patient_id in self.profiles:
            self.profiles[patient_id]["reflexion_notes"].append(
                f"[{datetime.now().strftime('%Y-%m-%d')}] {note}"
            )
            # Keep only last 5
            self.profiles[patient_id]["reflexion_notes"] = \
                self.profiles[patient_id]["reflexion_notes"][-5:]
            self._save_profiles()

    def update_outcome(self, patient_id: str, outcome: str):
        """Update the outcome of the most recent care event."""
        if patient_id in self.profiles:
            history = self.profiles[patient_id]["care_history"]
            if history:
                history[-1]["outcome"] = outcome
                self._save_profiles()
