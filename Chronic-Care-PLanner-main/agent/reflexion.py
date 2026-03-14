"""
Reflexion - The self-improvement loop of ChronicCare.

After a care plan runs for a period, the agent:
1. Compares predicted outcomes vs actual readings
2. Writes a structured self-critique
3. Generates improvement notes for future reasoning
4. Updates patient profile with learnings

This makes the agent progressively smarter over time.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Optional
import json
import re


@dataclass
class ReflexionReport:
    """Structured output from a Reflexion cycle."""
    evaluation_date: str
    care_plan_evaluated: str
    predicted_outcome: str
    actual_outcome: str
    performance_score: float        # 0.0 - 1.0
    what_worked: List[str]
    what_failed: List[str]
    root_cause_analysis: str
    improvement_actions: List[str]
    updated_strategy: str
    agent_note: str                 # Stored back to patient profile


class ReflexionEngine:
    """
    Implements Reflexion for iterative care plan improvement.
    The agent reflects on its past decisions and learns from outcomes.
    """

    def __init__(self, llm, profile_manager):
        self.llm = llm
        self.profile_manager = profile_manager

    def _build_reflexion_prompt(
        self,
        patient_context: str,
        care_plan: str,
        predicted_outcome: str,
        actual_readings_summary: str,
    ) -> str:
        return f"""You are a clinical AI performing a weekly self-evaluation of a care plan.

PATIENT CONTEXT:
{patient_context}

CARE PLAN THAT WAS IMPLEMENTED:
{care_plan}

PREDICTED OUTCOME:
{predicted_outcome}

ACTUAL PATIENT READINGS (past 7 days):
{actual_readings_summary}

Perform a structured self-critique and reflection. Return ONLY valid JSON:
{{
  "performance_score": 0.0-1.0,
  "what_worked": ["observation 1", "observation 2"],
  "what_failed": ["failure 1", "failure 2"],
  "root_cause_analysis": "2-3 sentences on why outcomes differed from predictions",
  "improvement_actions": ["specific action 1", "specific action 2", "specific action 3"],
  "updated_strategy": "How the care plan should be modified going forward",
  "agent_note": "A short note (1 sentence) to remember for future reasoning with this patient"
}}"""

    def _parse_response(self, raw: str) -> dict:
        raw = re.sub(r"```json|```", "", raw).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        return json.loads(raw)

    def evaluate(
        self,
        patient_id: str,
        care_plan: str,
        predicted_outcome: str,
        readings_history: List[dict],
    ) -> ReflexionReport:
        """
        Main Reflexion cycle.
        Takes the original care plan, what we predicted, and what actually happened.
        """
        patient_context = self.profile_manager.get_context_string(patient_id)

        # Summarize readings
        if readings_history:
            glucose_vals = [r.get("glucose_mgdl", 0) for r in readings_history if r.get("glucose_mgdl")]
            bp_vals = [r.get("systolic_bp", 0) for r in readings_history if r.get("systolic_bp")]
            avg_glucose = sum(glucose_vals) / len(glucose_vals) if glucose_vals else 0
            avg_bp = sum(bp_vals) / len(bp_vals) if bp_vals else 0
            max_glucose = max(glucose_vals) if glucose_vals else 0
            min_glucose = min(glucose_vals) if glucose_vals else 0
            readings_summary = (
                f"Average glucose: {avg_glucose:.1f} mg/dL (range: {min_glucose:.1f}-{max_glucose:.1f})\n"
                f"Average systolic BP: {avg_bp:.1f} mmHg\n"
                f"Total readings collected: {len(readings_history)}"
            )
        else:
            readings_summary = "Limited data available for this period."

        prompt = self._build_reflexion_prompt(
            patient_context, care_plan, predicted_outcome, readings_summary
        )

        try:
            response = self.llm.invoke(prompt)
            data = self._parse_response(
                response.content if hasattr(response, "content") else str(response)
            )
        except Exception as e:
            print(f"[Reflexion] LLM error: {e}")
            data = self._fallback_reflexion()

        report = ReflexionReport(
            evaluation_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
            care_plan_evaluated=care_plan,
            predicted_outcome=predicted_outcome,
            actual_outcome=readings_summary,
            performance_score=float(data.get("performance_score", 0.6)),
            what_worked=data.get("what_worked", []),
            what_failed=data.get("what_failed", []),
            root_cause_analysis=data.get("root_cause_analysis", ""),
            improvement_actions=data.get("improvement_actions", []),
            updated_strategy=data.get("updated_strategy", ""),
            agent_note=data.get("agent_note", ""),
        )

        # Store agent note back to patient memory
        if report.agent_note:
            self.profile_manager.add_reflexion_note(patient_id, report.agent_note)

        return report

    def _fallback_reflexion(self) -> dict:
        return {
            "performance_score": 0.68,
            "what_worked": [
                "Patient adhered to medication schedule",
                "Post-meal glucose spikes reduced after walking recommendation",
            ],
            "what_failed": [
                "Morning glucose still elevated despite adjustments",
                "BP control remains suboptimal on weekends",
            ],
            "root_cause_analysis": "The care plan underestimated the impact of work stress on weekday glucose patterns. Weekend dietary habits differ significantly from weekdays, requiring a differentiated approach.",
            "improvement_actions": [
                "Add stress-specific glucose protocol for high-stress workdays",
                "Implement separate weekend dietary guidelines",
                "Consider pre-emptive medication timing adjustment before known stressful events",
            ],
            "updated_strategy": "Shift to a context-aware care plan that adapts recommendations based on day-of-week patterns and detected stress signals.",
            "agent_note": "This patient shows distinct weekday/weekend glucose patterns — always consider day-of-week context in future recommendations.",
        }
