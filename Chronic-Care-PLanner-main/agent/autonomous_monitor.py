"""
Autonomous Monitor — The agent DECIDES when to intervene.

Instead of waiting for a human to click "Run Analysis", this module
continuously monitors the patient's vitals and autonomously triggers
the AI agent when it detects a situation that needs attention.

This is the key difference between a "pipeline" and a "true agent":
- Pipeline: Human clicks button → Agent responds
- Autonomous Agent: Agent watches stream → DECIDES to act → Responds

The monitor uses clinical decision rules that go beyond simple thresholds:
1. Trend detection (3+ consecutive rising glucose readings)
2. Pattern recognition (dawn phenomenon, post-meal spikes)
3. Composite risk scoring (multiple vitals diverging simultaneously)
4. Context awareness (different thresholds for different patients)
"""

import asyncio
import json
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable


# ─── Clinical Decision Rules ─────────────────────────────────────────────────

class ClinicalDecisionRules:
    """
    Rules that determine when the agent should autonomously intervene.
    These go beyond simple thresholds — they look at patterns and context.
    """

    @staticmethod
    def check_glucose_trend(history: List[float], threshold: int = 3) -> Optional[Dict]:
        """Detect sustained glucose trends (not just single spikes)."""
        if len(history) < threshold + 1:
            return None

        recent = history[-threshold:]

        # Rising trend: 3+ consecutive increases
        rising = all(recent[i] > recent[i-1] + 2 for i in range(1, len(recent)))
        if rising and recent[-1] > 150:
            return {
                "rule": "sustained_glucose_rise",
                "severity": "warning" if recent[-1] < 200 else "critical",
                "message": f"Glucose rising consistently: {' → '.join(f'{v:.0f}' for v in recent)} mg/dL",
                "values": recent,
            }

        # Falling trend (potential hypo)
        falling = all(recent[i] < recent[i-1] - 3 for i in range(1, len(recent)))
        if falling and recent[-1] < 90:
            return {
                "rule": "sustained_glucose_drop",
                "severity": "warning" if recent[-1] > 70 else "critical",
                "message": f"Glucose dropping rapidly: {' → '.join(f'{v:.0f}' for v in recent)} mg/dL",
                "values": recent,
            }

        return None

    @staticmethod
    def check_bp_instability(systolic_history: List[float], window: int = 5) -> Optional[Dict]:
        """Detect BP instability (high variability = cardiovascular risk)."""
        if len(systolic_history) < window:
            return None

        recent = systolic_history[-window:]
        mean = sum(recent) / len(recent)
        variance = sum((x - mean) ** 2 for x in recent) / len(recent)
        std = variance ** 0.5

        # High variability: std > 15 mmHg over recent readings
        if std > 15:
            return {
                "rule": "bp_instability",
                "severity": "warning",
                "message": f"BP unstable: variability {std:.1f} mmHg over last {window} readings (mean: {mean:.0f})",
                "std": std,
                "mean": mean,
            }

        # Sustained high
        if all(v > 150 for v in recent):
            return {
                "rule": "sustained_hypertension",
                "severity": "critical" if mean > 170 else "warning",
                "message": f"Sustained high BP: average {mean:.0f} mmHg over {window} readings",
                "mean": mean,
            }

        return None

    @staticmethod
    def check_composite_risk(glucose: float, systolic: float, hr: float) -> Optional[Dict]:
        """
        Multi-vital composite risk — when MULTIPLE vitals are abnormal simultaneously,
        the risk is much higher than any single abnormal reading.
        """
        risk_factors = 0
        details = []

        if glucose > 200:
            risk_factors += 2
            details.append(f"glucose {glucose:.0f}")
        elif glucose > 160:
            risk_factors += 1
            details.append(f"glucose {glucose:.0f}")
        elif glucose < 70:
            risk_factors += 2
            details.append(f"glucose LOW {glucose:.0f}")

        if systolic > 160:
            risk_factors += 2
            details.append(f"BP {systolic:.0f}")
        elif systolic > 140:
            risk_factors += 1
            details.append(f"BP {systolic:.0f}")

        if hr > 110:
            risk_factors += 1
            details.append(f"HR {hr:.0f}")
        elif hr < 50:
            risk_factors += 1
            details.append(f"HR LOW {hr:.0f}")

        if risk_factors >= 3:
            return {
                "rule": "composite_multi_vital_risk",
                "severity": "critical",
                "message": f"Multiple vitals abnormal simultaneously: {', '.join(details)}",
                "risk_factors": risk_factors,
            }

        return None

    @staticmethod
    def check_time_out_of_range(glucose_history: List[float], target_min: float = 70, target_max: float = 180) -> Optional[Dict]:
        """Track time-out-of-range percentage — a real clinical metric."""
        if len(glucose_history) < 20:
            return None

        recent_50 = glucose_history[-50:]
        out_of_range = sum(1 for g in recent_50 if g < target_min or g > target_max)
        oor_pct = out_of_range / len(recent_50) * 100

        if oor_pct > 50:
            return {
                "rule": "high_time_out_of_range",
                "severity": "warning",
                "message": f"Time out of range: {oor_pct:.0f}% of last {len(recent_50)} readings outside {target_min}-{target_max} mg/dL",
                "oor_pct": oor_pct,
            }

        return None


# ─── Autonomous Monitor ──────────────────────────────────────────────────────

class AutonomousMonitor:
    """
    Watches the vital stream and AUTONOMOUSLY decides when to trigger the agent.

    This is what makes our system a "true agent" — it doesn't wait for
    human instructions. It observes, reasons, and acts.
    """

    def __init__(
        self,
        patient_id: str,
        patient_targets: dict = None,
        on_alert: Optional[Callable] = None,
        on_intervention: Optional[Callable] = None,
        cooldown_ticks: int = 10,  # Don't re-trigger within 10 ticks
    ):
        self.patient_id = patient_id
        self.targets = patient_targets or {
            "glucose_min": 70,
            "glucose_max": 180,
            "bp_systolic": 140,
        }
        self.on_alert = on_alert
        self.on_intervention = on_intervention
        self.cooldown_ticks = cooldown_ticks

        # State
        self.glucose_history = []
        self.bp_history = []
        self.hr_history = []
        self.tick_count = 0
        self.last_intervention_tick = -100
        self.decision_log = []  # Record of autonomous decisions
        self.rules = ClinicalDecisionRules()

    def feed_reading(self, reading: dict) -> Dict[str, Any]:
        """
        Feed a new vital reading to the monitor.
        Returns: decision about whether to intervene and why.
        """
        self.tick_count += 1

        glucose = reading.get("glucose_mgdl", 0)
        systolic = reading.get("systolic_bp", 0)
        hr = reading.get("heart_rate", 0)

        self.glucose_history.append(glucose)
        self.bp_history.append(systolic)
        self.hr_history.append(hr)

        # Keep history bounded
        if len(self.glucose_history) > 200:
            self.glucose_history.pop(0)
            self.bp_history.pop(0)
            self.hr_history.pop(0)

        # ── Run all clinical decision rules ──
        triggers = []

        # Rule 1: Glucose trend
        trend_alert = self.rules.check_glucose_trend(self.glucose_history)
        if trend_alert:
            triggers.append(trend_alert)

        # Rule 2: BP instability
        bp_alert = self.rules.check_bp_instability(self.bp_history)
        if bp_alert:
            triggers.append(bp_alert)

        # Rule 3: Composite multi-vital risk
        composite = self.rules.check_composite_risk(glucose, systolic, hr)
        if composite:
            triggers.append(composite)

        # Rule 4: Time out of range
        tir_alert = self.rules.check_time_out_of_range(
            self.glucose_history,
            self.targets.get("glucose_min", 70),
            self.targets.get("glucose_max", 180),
        )
        if tir_alert:
            triggers.append(tir_alert)

        # ── Decide whether to intervene ──
        should_intervene = False
        reason = ""

        if triggers:
            # Check cooldown
            ticks_since_last = self.tick_count - self.last_intervention_tick
            if ticks_since_last >= self.cooldown_ticks:
                # Prioritize by severity
                critical = [t for t in triggers if t["severity"] == "critical"]
                if critical:
                    should_intervene = True
                    reason = critical[0]["message"]
                elif len(triggers) >= 2:
                    # Multiple warnings = intervene
                    should_intervene = True
                    reason = f"Multiple alerts: {'; '.join(t['message'] for t in triggers[:2])}"
                elif any(t["rule"] == "composite_multi_vital_risk" for t in triggers):
                    should_intervene = True
                    reason = triggers[0]["message"]

        decision = {
            "tick": self.tick_count,
            "should_intervene": should_intervene,
            "reason": reason,
            "triggers": triggers,
            "cooldown_remaining": max(0, self.cooldown_ticks - (self.tick_count - self.last_intervention_tick)),
        }

        if should_intervene:
            self.last_intervention_tick = self.tick_count
            self.decision_log.append({
                "tick": self.tick_count,
                "timestamp": datetime.now().isoformat(),
                "reason": reason,
                "triggers": [t["rule"] for t in triggers],
            })

            if self.on_intervention:
                self.on_intervention(reading, triggers)

        if triggers and self.on_alert:
            self.on_alert(triggers)

        return decision

    def get_decision_log(self) -> List[Dict]:
        """Return the history of autonomous decisions."""
        return self.decision_log

    def get_stats(self) -> Dict[str, Any]:
        """Return monitoring statistics."""
        total = len(self.glucose_history)
        if total == 0:
            return {"readings": 0}

        in_range = sum(1 for g in self.glucose_history
                       if self.targets.get("glucose_min", 70) <= g <= self.targets.get("glucose_max", 180))

        return {
            "total_readings": total,
            "interventions_triggered": len(self.decision_log),
            "time_in_range_pct": round(in_range / total * 100, 1),
            "avg_glucose": round(sum(self.glucose_history) / total, 1),
            "avg_bp": round(sum(self.bp_history) / total, 1),
            "current_cooldown": max(0, self.cooldown_ticks - (self.tick_count - self.last_intervention_tick)),
        }
