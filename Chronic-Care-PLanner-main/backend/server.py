"""
ChronicCare Planner — FastAPI Backend
Exposes the agent, IoT simulator, and patient data as REST + SSE APIs.

Run with:  uvicorn backend.server:app --reload --port 8000
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import json
import asyncio
from datetime import datetime

from iot.simulator import get_simulator, EventType, PATIENT_PROFILES as IOT_PROFILES
from iot.clinical_data_engine import get_clinical_engine, ClinicalDataEngine
from memory.patient_profile import PatientProfileManager, DEFAULT_PROFILES
from memory.milvus_store import get_memory_store
from agent.autonomous_monitor import AutonomousMonitor
from agent.tools import TOOL_REGISTRY, select_tools, execute_tools, format_tool_results

# ─── App Init ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ChronicCare Planner API",
    description="Agentic AI for Long-Term Disease Management",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

profile_manager = PatientProfileManager()

# Agent singleton (lazy-loaded)
_agent = None
_agent_logs = []

# Autonomous monitors (per-patient)
_monitors = {}
_monitor_logs = []

def get_monitor(patient_id: str) -> AutonomousMonitor:
    if patient_id not in _monitors:
        profile = DEFAULT_PROFILES.get(patient_id, {})
        targets = {
            "glucose_min": profile.get("target_glucose_min", 70),
            "glucose_max": profile.get("target_glucose_max", 180),
            "bp_systolic": profile.get("target_bp_systolic", 140),
        }
        def on_alert(triggers):
            _monitor_logs.append({
                "timestamp": datetime.now().isoformat(),
                "patient_id": patient_id,
                "type": "alert",
                "triggers": [t["message"] for t in triggers],
            })
        _monitors[patient_id] = AutonomousMonitor(
            patient_id=patient_id,
            patient_targets=targets,
            on_alert=on_alert,
        )
    return _monitors[patient_id]

def get_agent(patient_id: str = "P001"):
    global _agent
    try:
        from agent.core_agent import ChronicCareAgent
        def log_step(msg):
            _agent_logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            if len(_agent_logs) > 50:
                _agent_logs.pop(0)
        _agent = ChronicCareAgent(patient_id=patient_id, on_step=log_step)
        return _agent
    except Exception as e:
        print(f"[Server] Agent init failed: {e}")
        return None


# ─── Request Models ───────────────────────────────────────────────────────────

class TriggerEventRequest(BaseModel):
    patient_id: str = "P001"
    event_type: str = "post_meal_spike"
    duration: int = 15

class ChatRequest(BaseModel):
    patient_id: str = "P001"
    message: str

class AnalyzeRequest(BaseModel):
    patient_id: str = "P001"

class ReflexionRequest(BaseModel):
    patient_id: str = "P001"
    care_plan: str = "Maintain current medication schedule and lifestyle modifications."


# API routes below — static files mounted at end of file


@app.get("/api/patients")
async def list_patients():
    """Get all patients with their profiles."""
    patients = []
    for pid, profile in profile_manager.profiles.items():
        iot = IOT_PROFILES.get(pid, {})
        patients.append({
            "id": pid,
            "name": profile["name"],
            "age": profile["age"],
            "gender": profile["gender"],
            "conditions": profile["conditions"],
            "medications": profile["medications"],
            "allergies": profile.get("allergies", []),
            "lifestyle": profile.get("lifestyle", {}),
            "targets": {
                "glucose_min": profile["target_glucose_min"],
                "glucose_max": profile["target_glucose_max"],
                "bp_systolic": profile["target_bp_systolic"],
                "bp_diastolic": profile["target_bp_diastolic"],
            },
            "care_history": profile.get("care_history", []),
            "reflexion_notes": profile.get("reflexion_notes", []),
        })
    return {"patients": patients}


@app.get("/api/pima")
async def get_pima_data():
    """Get real data from the UCI PIMA Diabetes Dataset (768 patients)."""
    from iot.clinical_data_engine import load_pima_dataset, get_pima_stats
    import numpy as np

    df = load_pima_dataset()
    stats = get_pima_stats()

    # Generate patient previews from real PIMA data
    INDIAN_NAMES_F = ["Aadhya", "Ananya", "Diya", "Ishani", "Kavya", "Meera", "Nisha", "Pooja", "Riya", "Sana",
                      "Shreya", "Simran", "Tanvi", "Vedika", "Zara", "Aisha", "Bhavna", "Charvi", "Deepa", "Ekta",
                      "Fatima", "Gauri", "Hina", "Isha", "Jiya", "Kiara", "Lata", "Mansi", "Nandini", "Osheen"]
    LAST_NAMES = ["Sharma", "Patel", "Singh", "Kumar", "Gupta", "Reddy", "Mehta", "Joshi", "Rao", "Nair",
                  "Iyer", "Chatterjee", "Banerjee", "Mishra", "Malhotra", "Kapoor", "Verma", "Saxena", "Das", "Bose"]

    pima_patients = []
    if not df.empty:
        # Sample 20 representative patients from the real dataset
        sample = df.sample(min(20, len(df)), random_state=42)
        for idx, (_, row) in enumerate(sample.iterrows()):
            age = int(row["Age"])
            glucose = row["Glucose"] if not np.isnan(row["Glucose"]) else 120
            bp = row["BloodPressure"] if not np.isnan(row["BloodPressure"]) else 72
            bmi = row["BMI"] if not np.isnan(row["BMI"]) else 30
            insulin = row["Insulin"] if not np.isnan(row["Insulin"]) else 80
            outcome = int(row["Outcome"])

            name = INDIAN_NAMES_F[idx % len(INDIAN_NAMES_F)]
            last = LAST_NAMES[idx % len(LAST_NAMES)]

            conditions = []
            if outcome == 1:
                conditions.append("Type 2 Diabetes")
            if bp > 80:
                conditions.append("Hypertension")
            if bmi > 35:
                conditions.append("Obesity")

            risk = "High" if outcome == 1 and bmi > 33 else "Moderate" if outcome == 1 else "Low"

            pima_patients.append({
                "pima_id": f"PIMA-{idx + 1:03d}",
                "name": f"{name} {last}",
                "age": age,
                "gender": "Female",  # PIMA dataset is all female (Pima Indian women)
                "glucose_ogtt": round(float(glucose), 1),
                "bp_diastolic": round(float(bp), 1),
                "bmi": round(float(bmi), 1),
                "insulin": round(float(insulin), 1),
                "pregnancies": int(row["Pregnancies"]),
                "diabetes_pedigree": round(float(row["DiabetesPedigree"]), 3),
                "diabetic": outcome == 1,
                "conditions": conditions,
                "risk_level": risk,
            })

    return {
        "dataset_info": {
            "name": "UCI PIMA Indians Diabetes Dataset",
            "total_records": stats.get("total_patients", 0),
            "diabetic": stats.get("diabetic_patients", 0),
            "non_diabetic": stats.get("non_diabetic_patients", 0),
            "source": "https://archive.ics.uci.edu/ml/datasets/pima+indians+diabetes",
        },
        "statistics": stats,
        "sample_patients": pima_patients,
    }


@app.get("/api/patients/{patient_id}")
async def get_patient(patient_id: str):
    """Get detailed patient profile."""
    profile = profile_manager.get_profile(patient_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Patient not found")
    context = profile_manager.get_context_string(patient_id)
    return {"profile": profile, "context_summary": context}


@app.get("/api/vitals/{patient_id}")
async def get_vitals(patient_id: str):
    """Get a single reading from the clinical data engine."""
    if patient_id not in profile_manager.profiles:
        raise HTTPException(status_code=404, detail="Patient not found in profiles")
    sim = get_clinical_engine(patient_id, profile_manager.profiles)
    reading = sim.get_reading()
    return reading

@app.get("/api/vitals/{patient_id}/stream")
async def stream_vitals(patient_id: str):
    """SSE stream with PIMA-backed clinical engine + autonomous monitoring."""
    if patient_id not in profile_manager.profiles:
        raise HTTPException(status_code=404, detail="Patient not found")

    async def event_generator():
        sim = get_clinical_engine(patient_id, profile_manager.profiles)
        monitor = get_monitor(patient_id)
        while True:
            reading = sim.get_reading()
            # Feed to autonomous monitor — it decides if intervention is needed
            decision = monitor.feed_reading(reading)
            reading["autonomous_decision"] = decision
            reading["monitor_stats"] = monitor.get_stats()
            yield f"data: {json.dumps(reading)}\n\n"
            await asyncio.sleep(2)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/vitals/{patient_id}/history")
async def get_vitals_history(patient_id: str, hours: int = 24):
    """Get historical vital data."""
    if patient_id not in profile_manager.profiles:
        raise HTTPException(status_code=404, detail="Patient not found")
    sim = get_clinical_engine(patient_id, profile_manager.profiles)
    history = sim.generate_historical_data(hours)
    return {"history": history, "count": len(history)}


@app.post("/api/events/trigger")
async def trigger_event(req: TriggerEventRequest):
    """Trigger a simulated health event."""
    if req.patient_id not in profile_manager.profiles:
        raise HTTPException(status_code=404, detail="Patient not found")
    sim = get_clinical_engine(req.patient_id, profile_manager.profiles)
    sim.trigger_event(req.event_type, req.duration)
    return {"status": "triggered", "event": req.event_type, "duration": req.duration}


@app.get("/api/monitor/{patient_id}")
async def get_monitor_status(patient_id: str):
    """Get the autonomous monitor's decision log and stats."""
    monitor = get_monitor(patient_id)
    return {
        "patient_id": patient_id,
        "stats": monitor.get_stats(),
        "decision_log": monitor.get_decision_log()[-10:],  # Last 10 decisions
        "recent_alerts": _monitor_logs[-10:],
    }


@app.get("/api/tools")
async def list_tools():
    """List all available clinical tools."""
    return {
        "tools": [
            {"name": t["name"], "description": t["description"]}
            for t in TOOL_REGISTRY.values()
        ],
        "count": len(TOOL_REGISTRY),
    }


@app.post("/api/tools/execute")
async def run_tools(req: AnalyzeRequest):
    """Execute clinical tools autonomously for a patient."""
    profile = profile_manager.get_profile(req.patient_id)
    sim = get_clinical_engine(req.patient_id, profile_manager.profiles)
    reading = sim.get_reading()

    # Agent autonomously selects which tools to use
    selected = select_tools(
        f"Patient {req.patient_id} assessment",
        profile,
        reading,
    )

    results = execute_tools(selected, profile, reading=reading)

    return {
        "patient_id": req.patient_id,
        "tools_selected": selected,
        "tool_results": results,
        "tool_context": format_tool_results(results),
    }


@app.post("/api/agent/analyze")
async def analyze_event(req: AnalyzeRequest):
    """Run the full AI agent pipeline on current vitals."""
    global _agent, _agent_logs
    _agent_logs.clear()

    sim = get_clinical_engine(req.patient_id, profile_manager.profiles)
    # Trigger a spike so there's something interesting to analyze
    reading = sim.get_reading()

    try:
        agent = get_agent(req.patient_id)
        if not agent:
            return _fallback_analysis(reading)

        result = agent.respond_to_event(reading)

        response = {
            "situation": result["situation"],
            "is_alert": result["is_alert"],
            "quick_response": result["quick_response"],
            "logs": _agent_logs.copy(),
            "reading": reading,
        }

        if result.get("tot_result"):
            tot = result["tot_result"]
            response["tree_of_thoughts"] = {
                "rag_context": tot.rag_context,
                "reasoning_summary": tot.reasoning_summary,
                "branches": [
                    {
                        "strategy_name": b.strategy_name,
                        "description": b.description,
                        "immediate_actions": b.immediate_actions,
                        "monitoring_plan": b.monitoring_plan,
                        "risk_level": b.risk_level,
                        "effectiveness_score": b.effectiveness_score,
                        "safety_score": b.safety_score,
                        "feasibility_score": b.feasibility_score,
                        "total_score": b.total_score,
                        "selected": b.selected,
                    }
                    for b in tot.branches
                ],
            }
        return response

    except Exception as e:
        return _fallback_analysis(reading, str(e))


def _fallback_analysis(reading, error=None):
    """Demo-mode analysis when LLM is unavailable."""
    glucose = reading.get("glucose_mgdl", 0)
    systolic = reading.get("systolic_bp", 0)

    return {
        "situation": f"Glucose: {glucose} mg/dL, BP: {systolic}/{reading.get('diastolic_bp', 0)} mmHg",
        "is_alert": len(reading.get("alerts", [])) > 0,
        "quick_response": "Monitoring active. Current readings are being tracked by the agent.",
        "reading": reading,
        "logs": _agent_logs.copy(),
        "demo_mode": True,
        "error": error,
        "tree_of_thoughts": {
            "rag_context": [
                "ADA Guidelines: Target HbA1c below 7% for most adults with diabetes.",
                "Post-meal glucose should be below 180 mg/dL two hours after eating.",
                "Regular physical activity improves insulin sensitivity.",
            ],
            "reasoning_summary": "Agent evaluated 3 strategies and selected the optimal approach based on patient safety and effectiveness.",
            "branches": [
                {
                    "strategy_name": "Conservative Lifestyle Modification",
                    "description": "Focus on dietary adjustments and increased physical activity.",
                    "immediate_actions": ["Post-meal 15-minute walk", "Reduce carb portion at next meal", "Increase water intake"],
                    "monitoring_plan": "Check glucose every 2 hours for the next 6 hours.",
                    "risk_level": "Low",
                    "effectiveness_score": 0.72,
                    "safety_score": 0.95,
                    "feasibility_score": 0.88,
                    "total_score": 0.85,
                    "selected": False,
                },
                {
                    "strategy_name": "Medication Timing Adjustment",
                    "description": "Optimize timing of existing medications for better glucose control.",
                    "immediate_actions": ["Take Metformin 30 min before meals", "Monitor pre-meal glucose", "Log all food intake"],
                    "monitoring_plan": "Track pre and post-meal glucose for 48 hours.",
                    "risk_level": "Low-Medium",
                    "effectiveness_score": 0.82,
                    "safety_score": 0.88,
                    "feasibility_score": 0.80,
                    "total_score": 0.83,
                    "selected": True,
                },
                {
                    "strategy_name": "Physician Escalation",
                    "description": "Recommend scheduling an appointment for medication review.",
                    "immediate_actions": ["Schedule appointment within 48 hours", "Prepare glucose log for physician", "Continue current medications"],
                    "monitoring_plan": "Intensive monitoring until physician visit.",
                    "risk_level": "None",
                    "effectiveness_score": 0.90,
                    "safety_score": 0.99,
                    "feasibility_score": 0.65,
                    "total_score": 0.85,
                    "selected": False,
                },
            ],
        },
    }


@app.post("/api/agent/reflexion")
async def run_reflexion(req: ReflexionRequest):
    """Run the Reflexion self-evaluation cycle."""
    global _agent, _agent_logs

    sim = get_clinical_engine(req.patient_id, profile_manager.profiles)
    history = sim.generate_historical_data(hours=24)

    try:
        agent = get_agent(req.patient_id)
        if agent:
            report = agent.run_reflexion(req.care_plan, history[-50:])
            return {
                "evaluation_date": report.evaluation_date,
                "care_plan_evaluated": report.care_plan_evaluated,
                "performance_score": report.performance_score,
                "what_worked": report.what_worked,
                "what_failed": report.what_failed,
                "root_cause_analysis": report.root_cause_analysis,
                "improvement_actions": report.improvement_actions,
                "updated_strategy": report.updated_strategy,
                "agent_note": report.agent_note,
            }
    except Exception as e:
        print(f"[Server] Reflexion error: {e}")

    # Fallback demo response
    return {
        "evaluation_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "care_plan_evaluated": req.care_plan,
        "performance_score": 0.72,
        "what_worked": [
            "Patient adhered to medication schedule",
            "Post-meal glucose spikes reduced after walking recommendation",
        ],
        "what_failed": [
            "Morning glucose still elevated despite adjustments",
            "BP control remains suboptimal on weekends",
        ],
        "root_cause_analysis": "The care plan underestimated the impact of work stress on weekday glucose patterns. Weekend dietary habits differ significantly from weekdays.",
        "improvement_actions": [
            "Add stress-specific glucose protocol for high-stress workdays",
            "Implement separate weekend dietary guidelines",
            "Consider pre-emptive medication timing adjustment before known stressful events",
        ],
        "updated_strategy": "Shift to a context-aware care plan that adapts recommendations based on day-of-week patterns.",
        "agent_note": "This patient shows distinct weekday/weekend glucose patterns — always consider day-of-week context.",
        "demo_mode": True,
    }


@app.post("/api/agent/chat")
async def chat(req: ChatRequest):
    """Chat with the AI agent about a patient."""
    try:
        agent = get_agent(req.patient_id)
        if agent:
            response = agent.chat(req.message)
            return {"response": response, "patient_id": req.patient_id}
    except Exception as e:
        print(f"[Server] Chat error: {e}")

    # Fallback
    context = profile_manager.get_context_string(req.patient_id)
    return {
        "response": f"I'm analyzing the situation for this patient. Based on their profile, here are my observations:\n\n{context}\n\nPlease ensure Ollama is running with the Mistral model for full AI-powered responses.",
        "patient_id": req.patient_id,
        "demo_mode": True,
    }


@app.get("/api/knowledge")
async def get_knowledge():
    """Get the medical knowledge base entries."""
    from memory.milvus_store import MEDICAL_KNOWLEDGE
    return {"documents": MEDICAL_KNOWLEDGE, "count": len(MEDICAL_KNOWLEDGE)}


@app.get("/api/status")
async def get_status():
    """Check system status (Ollama, Milvus, etc.)."""
    ollama_ok = False
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except:
        pass

    return {
        "ollama": ollama_ok,
        "patients_loaded": len(profile_manager.profiles),
        "agent_ready": _agent is not None,
        "timestamp": datetime.now().isoformat(),
    }


# ─── Mount static files LAST (so API routes take priority) ───────────────────
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")

