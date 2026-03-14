"""
IoT Simulator - Generates realistic glucose, BP, and heart rate data.
Mimics real devices like Dexcom CGM and Omron BP monitors.
"""

import random
import time
import json
import math
from datetime import datetime, timedelta
from typing import Generator

# ─── Patient Profiles ────────────────────────────────────────────────────────

PATIENT_PROFILES = {
    "P001": {
        "name": "Arjun Sharma",
        "age": 52,
        "condition": "Type 2 Diabetes + Hypertension",
        "baseline_glucose": 140,
        "baseline_systolic": 145,
        "baseline_diastolic": 92,
        "baseline_hr": 78,
    },
    "P002": {
        "name": "Priya Mehta",
        "age": 45,
        "condition": "Type 1 Diabetes",
        "baseline_glucose": 120,
        "baseline_systolic": 118,
        "baseline_diastolic": 76,
        "baseline_hr": 72,
    },
    "P003": {
        "name": "Rajesh Kumar",
        "age": 65,
        "condition": "Type 2 Diabetes + Hypertension + CKD",
        "baseline_glucose": 155,
        "baseline_systolic": 150,
        "baseline_diastolic": 95,
        "baseline_hr": 82,
    },
    "P004": {
        "name": "Sneha Reddy",
        "age": 38,
        "condition": "Gestational Diabetes + Mild HTN",
        "baseline_glucose": 105,
        "baseline_systolic": 125,
        "baseline_diastolic": 80,
        "baseline_hr": 85,
    },
}


# ─── Event Types ──────────────────────────────────────────────────────────────

class EventType:
    NORMAL = "normal"
    POST_MEAL = "post_meal_spike"
    STRESS = "stress_spike"
    HYPOGLYCEMIA = "hypoglycemia"
    HYPERTENSIVE_CRISIS = "hypertensive_crisis"
    EXERCISE = "exercise"


# ─── Simulator Core ──────────────────────────────────────────────────────────

class HealthSimulator:
    """
    Simulates realistic IoT health device readings.
    Models time-of-day patterns, meal spikes, stress events.
    """

    def __init__(self, patient_id: str = "P001"):
        self.patient_id = patient_id
        self.profile = PATIENT_PROFILES[patient_id]
        self.current_event = EventType.NORMAL
        self.event_duration = 0
        self.tick = 0

    def _add_noise(self, value: float, noise_pct: float = 0.03) -> float:
        """Add realistic sensor noise."""
        noise = random.gauss(0, value * noise_pct)
        return round(value + noise, 1)

    def _time_of_day_factor(self) -> float:
        """Simulate dawn phenomenon — glucose rises in early morning."""
        hour = datetime.now().hour
        if 4 <= hour <= 8:
            return 1.15   # Dawn effect
        elif 12 <= hour <= 14:
            return 1.08   # Post-lunch natural rise
        elif 18 <= hour <= 20:
            return 1.06   # Dinner time
        elif 23 <= hour or hour <= 3:
            return 0.92   # Night dip
        return 1.0

    def trigger_event(self, event_type: str, duration_ticks: int = 10):
        """Manually trigger a health event (called from UI)."""
        self.current_event = event_type
        self.event_duration = duration_ticks
        print(f"[Simulator] Event triggered: {event_type} for {duration_ticks} ticks")

    def _get_event_multipliers(self):
        """Return glucose and BP multipliers based on current event."""
        multipliers = {"glucose": 1.0, "bp": 1.0, "hr": 1.0}

        if self.current_event == EventType.POST_MEAL:
            multipliers["glucose"] = 1.45
            multipliers["bp"] = 1.08
            multipliers["hr"] = 1.05

        elif self.current_event == EventType.STRESS:
            multipliers["glucose"] = 1.35
            multipliers["bp"] = 1.25
            multipliers["hr"] = 1.20

        elif self.current_event == EventType.HYPOGLYCEMIA:
            multipliers["glucose"] = 0.52
            multipliers["bp"] = 0.92
            multipliers["hr"] = 1.30   # Compensatory tachycardia

        elif self.current_event == EventType.HYPERTENSIVE_CRISIS:
            multipliers["glucose"] = 1.10
            multipliers["bp"] = 1.55
            multipliers["hr"] = 1.15

        elif self.current_event == EventType.EXERCISE:
            multipliers["glucose"] = 0.82
            multipliers["bp"] = 1.18
            multipliers["hr"] = 1.65

        return multipliers

    def get_reading(self) -> dict:
        """Generate one reading tick."""
        self.tick += 1

        # Decay event over time
        if self.event_duration > 0:
            self.event_duration -= 1
        else:
            self.current_event = EventType.NORMAL

        tod_factor = self._time_of_day_factor()
        mults = self._get_event_multipliers()
        p = self.profile

        # Compute vitals
        glucose = self._add_noise(p["baseline_glucose"] * tod_factor * mults["glucose"])
        systolic = self._add_noise(p["baseline_systolic"] * mults["bp"])
        diastolic = self._add_noise(p["baseline_diastolic"] * mults["bp"] * 0.95)
        heart_rate = self._add_noise(p["baseline_hr"] * mults["hr"])

        # Clamp to physiologically realistic ranges
        glucose = max(40, min(400, glucose))
        systolic = max(80, min(220, systolic))
        diastolic = max(50, min(130, diastolic))
        heart_rate = max(40, min(180, heart_rate))

        return {
            "timestamp": datetime.now().isoformat(),
            "patient_id": self.patient_id,
            "patient_name": p["name"],
            "glucose_mgdl": round(glucose, 1),
            "systolic_bp": round(systolic, 1),
            "diastolic_bp": round(diastolic, 1),
            "heart_rate": round(heart_rate, 1),
            "event": self.current_event,
            "alerts": self._check_alerts(glucose, systolic, diastolic, heart_rate),
        }

    def _check_alerts(self, glucose, systolic, diastolic, hr) -> list:
        """Generate clinical alerts based on readings."""
        alerts = []
        if glucose > 250:
            alerts.append({"level": "critical", "msg": f"Severe hyperglycemia: {glucose} mg/dL"})
        elif glucose > 180:
            alerts.append({"level": "warning", "msg": f"Elevated glucose: {glucose} mg/dL"})
        elif glucose < 70:
            alerts.append({"level": "critical", "msg": f"Hypoglycemia detected: {glucose} mg/dL"})

        if systolic > 180:
            alerts.append({"level": "critical", "msg": f"Hypertensive crisis: {systolic}/{diastolic} mmHg"})
        elif systolic > 140:
            alerts.append({"level": "warning", "msg": f"Elevated BP: {systolic}/{diastolic} mmHg"})

        if hr > 120:
            alerts.append({"level": "warning", "msg": f"Tachycardia: {hr} bpm"})

        return alerts

    def generate_historical_data(self, hours: int = 24) -> list:
        """Generate past readings for chart initialization."""
        history = []
        base_time = datetime.now() - timedelta(hours=hours)
        for i in range(hours * 12):  # One reading every 5 min
            ts = base_time + timedelta(minutes=i * 5)
            hour = ts.hour
            # Simulate meal spikes at typical meal times
            glucose_mod = 1.0
            if 7 <= hour <= 8:
                glucose_mod = 1.3
            elif 12 <= hour <= 13:
                glucose_mod = 1.4
            elif 19 <= hour <= 20:
                glucose_mod = 1.35

            p = self.profile
            history.append({
                "timestamp": ts.isoformat(),
                "glucose_mgdl": round(self._add_noise(p["baseline_glucose"] * glucose_mod), 1),
                "systolic_bp": round(self._add_noise(p["baseline_systolic"]), 1),
                "diastolic_bp": round(self._add_noise(p["baseline_diastolic"]), 1),
                "heart_rate": round(self._add_noise(p["baseline_hr"]), 1),
            })
        return history


# ─── Singleton instance for Streamlit session ────────────────────────────────
_simulators = {}

def get_simulator(patient_id: str = "P001") -> HealthSimulator:
    if patient_id not in _simulators:
        _simulators[patient_id] = HealthSimulator(patient_id)
    return _simulators[patient_id]
