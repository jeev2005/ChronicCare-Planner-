"""
Clinical Tools — Toolkit for the ChronicCare Agent

The agent DECIDES which tools to call based on the situation.
This is what makes it a "true" agentic system — tool selection is autonomous.
"""

import json
import math
from typing import List, Dict, Any, Optional
from datetime import datetime


# ─── Tool Registry ────────────────────────────────────────────────────────────

TOOL_REGISTRY = {}


def tool(name: str, description: str):
    """Decorator to register a clinical tool."""
    def decorator(func):
        TOOL_REGISTRY[name] = {
            "name": name,
            "description": description,
            "function": func,
        }
        return func
    return decorator


# ─── Clinical Tools ───────────────────────────────────────────────────────────

@tool(
    name="check_drug_interactions",
    description="Check for potential drug interactions between the patient's medications. Use when the patient is on multiple medications or when considering a new recommendation."
)
def check_drug_interactions(medications: List[dict], **kwargs) -> Dict[str, Any]:
    """Check for known drug interactions."""
    KNOWN_INTERACTIONS = {
        ("Metformin", "Insulin Glargine"): {
            "severity": "moderate",
            "note": "Combined use increases hypoglycemia risk. Monitor glucose closely.",
        },
        ("Amlodipine", "Lisinopril"): {
            "severity": "low",
            "note": "Safe combination. Both treat hypertension via different mechanisms.",
        },
        ("Metformin", "Amlodipine"): {
            "severity": "low",
            "note": "No significant interaction. Safe to co-administer.",
        },
        ("Lisinopril", "Atorvastatin"): {
            "severity": "low",
            "note": "No significant interaction. Commonly prescribed together.",
        },
        ("Insulin Glargine", "Insulin Lispro"): {
            "severity": "moderate",
            "note": "Basal-bolus combo. Calculate total daily insulin to avoid stacking.",
        },
        ("Insulin Aspart", "Methyldopa"): {
            "severity": "low",
            "note": "Methyldopa may slightly alter insulin requirements. Monitor glucose.",
        },
    }

    med_names = [m["name"] for m in medications]
    interactions = []

    for i, m1 in enumerate(med_names):
        for m2 in med_names[i + 1:]:
            key = tuple(sorted([m1, m2]))
            if key in KNOWN_INTERACTIONS:
                interactions.append({
                    "drugs": [m1, m2],
                    **KNOWN_INTERACTIONS[key],
                })
            # Check reverse key
            key_rev = (key[1], key[0])
            if key_rev in KNOWN_INTERACTIONS and key not in KNOWN_INTERACTIONS:
                interactions.append({
                    "drugs": [m1, m2],
                    **KNOWN_INTERACTIONS[key_rev],
                })

    return {
        "tool": "check_drug_interactions",
        "medications_checked": med_names,
        "interactions_found": len(interactions),
        "interactions": interactions,
        "safe": all(i["severity"] == "low" for i in interactions) if interactions else True,
    }


@tool(
    name="calculate_risk_scores",
    description="Calculate clinical risk scores (cardiovascular risk, diabetes complication risk, time-in-range). Use for any patient assessment or when determining intervention urgency."
)
def calculate_risk_scores(
    glucose_history: List[float] = None,
    systolic_bp: float = 0,
    age: int = 0,
    conditions: List[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Calculate clinical risk metrics."""
    result = {"tool": "calculate_risk_scores"}

    # Time in Range (TIR) — key diabetes metric
    if glucose_history and len(glucose_history) > 0:
        in_range = sum(1 for g in glucose_history if 70 <= g <= 180)
        tir = in_range / len(glucose_history) * 100
        below_range = sum(1 for g in glucose_history if g < 70) / len(glucose_history) * 100
        above_range = sum(1 for g in glucose_history if g > 180) / len(glucose_history) * 100

        avg_glucose = sum(glucose_history) / len(glucose_history)
        estimated_a1c = (avg_glucose + 46.7) / 28.7  # eAG formula

        glucose_cv = (
            (sum((g - avg_glucose) ** 2 for g in glucose_history) / len(glucose_history)) ** 0.5
            / avg_glucose * 100
        ) if avg_glucose > 0 else 0

        result["glucose_metrics"] = {
            "time_in_range_pct": round(tir, 1),
            "time_below_range_pct": round(below_range, 1),
            "time_above_range_pct": round(above_range, 1),
            "average_glucose": round(avg_glucose, 1),
            "estimated_hba1c": round(estimated_a1c, 1),
            "glucose_variability_cv": round(glucose_cv, 1),
            "assessment": (
                "Excellent control" if tir > 70 else
                "Good control" if tir > 50 else
                "Needs improvement" if tir > 30 else
                "Poor control — intervention needed"
            ),
        }

    # Cardiovascular risk (simplified Framingham-inspired)
    if systolic_bp > 0 and age > 0:
        cv_risk_score = 0
        if age > 60: cv_risk_score += 3
        elif age > 50: cv_risk_score += 2
        elif age > 40: cv_risk_score += 1

        if systolic_bp > 180: cv_risk_score += 4
        elif systolic_bp > 160: cv_risk_score += 3
        elif systolic_bp > 140: cv_risk_score += 2
        elif systolic_bp > 130: cv_risk_score += 1

        if conditions:
            if any("diabetes" in c.lower() for c in conditions): cv_risk_score += 2
            if any("kidney" in c.lower() or "ckd" in c.lower() for c in conditions): cv_risk_score += 3
            if any("hypertension" in c.lower() for c in conditions): cv_risk_score += 1

        risk_pct = min(cv_risk_score * 4.5, 45)  # Cap at 45%
        result["cardiovascular_risk"] = {
            "score": cv_risk_score,
            "estimated_10yr_risk_pct": round(risk_pct, 1),
            "category": (
                "High" if risk_pct > 20 else
                "Moderate" if risk_pct > 10 else
                "Low"
            ),
        }

    return result


@tool(
    name="check_contraindications",
    description="Check if a proposed intervention is safe given the patient's allergies, conditions, and age. Use before recommending any medication changes or new interventions."
)
def check_contraindications(
    allergies: List[str] = None,
    conditions: List[str] = None,
    age: int = 0,
    proposed_action: str = "",
    **kwargs,
) -> Dict[str, Any]:
    """Check for contraindications."""
    warnings = []

    allergies = allergies or []
    conditions = conditions or []
    action_lower = proposed_action.lower()

    # Check pregnancy-related
    if any("gestational" in c.lower() or "pregnan" in c.lower() for c in conditions):
        if any(word in action_lower for word in ["ace inhibitor", "lisinopril", "statin", "nsaid", "ibuprofen"]):
            warnings.append({
                "severity": "critical",
                "warning": f"CONTRAINDICATED in pregnancy: {proposed_action}",
            })
        warnings.append({
            "severity": "info",
            "warning": "Patient is pregnant — all recommendations must be pregnancy-safe.",
        })

    # Check CKD-related
    if any("kidney" in c.lower() or "ckd" in c.lower() for c in conditions):
        if any(word in action_lower for word in ["nsaid", "ibuprofen", "contrast", "metformin"]):
            warnings.append({
                "severity": "high",
                "warning": f"Caution in CKD patients: {proposed_action}. May worsen renal function.",
            })

    # Check allergy-related
    for allergy in allergies:
        if allergy.lower() in action_lower:
            warnings.append({
                "severity": "critical",
                "warning": f"ALLERGY ALERT: Patient allergic to {allergy}. Cannot use {proposed_action}.",
            })

    # Check elderly-related
    if age > 65:
        if any(word in action_lower for word in ["aggressive", "intensive", "high dose"]):
            warnings.append({
                "severity": "moderate",
                "warning": "Elderly patient (>65) — use conservative dosing to avoid hypoglycemia/hypotension.",
            })

    return {
        "tool": "check_contraindications",
        "proposed_action": proposed_action,
        "warnings_found": len(warnings),
        "warnings": warnings,
        "safe_to_proceed": all(w["severity"] not in ["critical", "high"] for w in warnings) if warnings else True,
    }


@tool(
    name="search_clinical_guidelines",
    description="Search evidence-based clinical guidelines (ADA, JNC, NICE) for the patient's conditions. Use when making treatment or lifestyle recommendations."
)
def search_clinical_guidelines(
    condition: str = "",
    query: str = "",
    **kwargs,
) -> Dict[str, Any]:
    """Search clinical guidelines database."""
    GUIDELINES = {
        "diabetes_general": {
            "source": "ADA Standards of Care 2024",
            "recommendations": [
                "Target HbA1c <7.0% for most adults; <8.0% for elderly/complex patients",
                "SMBG or CGM for all insulin-treated patients",
                "Medical Nutrition Therapy (MNT) for all patients with diabetes",
                "150 min/week moderate-intensity physical activity",
                "Annual comprehensive foot examination",
            ],
        },
        "diabetes_glucose": {
            "source": "ADA Glycemic Targets 2024",
            "recommendations": [
                "Pre-meal glucose: 80-130 mg/dL",
                "Post-meal glucose (2h): <180 mg/dL",
                "Time in Range (70-180): >70% for most adults",
                "Time below range (<70): <4%",
                "Glucose variability (CV): <36% indicates stable control",
            ],
        },
        "hypertension": {
            "source": "JNC-8 & AHA/ACC 2024",
            "recommendations": [
                "Target BP <130/80 mmHg for most adults with hypertension",
                "First-line: ACE inhibitor, ARB, CCB, or thiazide diuretic",
                "Lifestyle: DASH diet, sodium <2300mg/day, regular exercise",
                "If BP >160/100: Start with 2-drug combination therapy",
                "Home BP monitoring recommended for all hypertensive patients",
            ],
        },
        "ckd_diabetes": {
            "source": "KDIGO 2024",
            "recommendations": [
                "Target HbA1c should not be <6.5% in CKD to avoid hypoglycemia",
                "SGLT2 inhibitors recommended for CKD + T2D (if eGFR >20)",
                "Avoid NSAIDs — nephrotoxic",
                "Adjust insulin doses as eGFR declines (reduced clearance)",
                "Monitor potassium when using ACE/ARB in CKD",
            ],
        },
        "gestational_diabetes": {
            "source": "ACOG Practice Bulletin 2024",
            "recommendations": [
                "Fasting glucose target: <95 mg/dL",
                "1-hour post-meal: <140 mg/dL; 2-hour: <120 mg/dL",
                "Insulin is first-line pharmacotherapy (NOT metformin in pregnancy)",
                "Avoid ACE inhibitors and statins during pregnancy",
                "Postpartum: Screen for T2D at 4-12 weeks after delivery",
            ],
        },
    }

    # Find relevant guidelines
    search_terms = (condition + " " + query).lower()
    matched = []
    for key, guideline in GUIDELINES.items():
        if any(term in search_terms for term in key.split("_")):
            matched.append(guideline)

    # Default: return general diabetes guidelines
    if not matched:
        matched = [GUIDELINES["diabetes_general"]]

    return {
        "tool": "search_clinical_guidelines",
        "query": search_terms.strip(),
        "guidelines_found": len(matched),
        "guidelines": matched,
    }


@tool(
    name="analyze_vital_trends",
    description="Analyze patterns in vital sign history (trends, volatility, time-of-day patterns). Use when you need to understand the bigger picture beyond a single reading."
)
def analyze_vital_trends(
    readings_history: List[dict] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Analyze trends in vital sign data."""
    if not readings_history or len(readings_history) < 3:
        return {"tool": "analyze_vital_trends", "error": "Insufficient data for trend analysis"}

    glucose_vals = [r.get("glucose_mgdl", 0) for r in readings_history if r.get("glucose_mgdl")]
    bp_vals = [r.get("systolic_bp", 0) for r in readings_history if r.get("systolic_bp")]

    result = {"tool": "analyze_vital_trends"}

    if glucose_vals:
        n = len(glucose_vals)
        recent = glucose_vals[-min(10, n):]
        older = glucose_vals[:max(1, n - 10)]

        avg_recent = sum(recent) / len(recent)
        avg_older = sum(older) / len(older)
        trend = "rising" if avg_recent > avg_older + 5 else "falling" if avg_recent < avg_older - 5 else "stable"

        # Count spikes
        spikes = sum(1 for g in glucose_vals if g > 200)
        hypos = sum(1 for g in glucose_vals if g < 70)

        result["glucose_trend"] = {
            "direction": trend,
            "recent_average": round(avg_recent, 1),
            "older_average": round(avg_older, 1),
            "spike_count": spikes,
            "hypo_count": hypos,
            "max_reading": round(max(glucose_vals), 1),
            "min_reading": round(min(glucose_vals), 1),
        }

    if bp_vals:
        n = len(bp_vals)
        recent = bp_vals[-min(10, n):]
        avg_recent = sum(recent) / len(recent)
        high_readings = sum(1 for b in bp_vals if b > 140)

        result["bp_trend"] = {
            "recent_average": round(avg_recent, 1),
            "high_reading_count": high_readings,
            "high_reading_pct": round(high_readings / n * 100, 1),
            "max_reading": round(max(bp_vals), 1),
        }

    # Alert count
    if readings_history:
        alert_readings = sum(1 for r in readings_history if r.get("alerts"))
        result["alert_frequency"] = {
            "total_alerts": alert_readings,
            "alert_rate_pct": round(alert_readings / len(readings_history) * 100, 1),
        }

    return result


# ─── Tool Selector (Autonomous Decision) ─────────────────────────────────────

def select_tools(situation: str, patient_profile: dict, reading: dict = None) -> List[str]:
    """
    The agent AUTONOMOUSLY decides which tools to use based on the situation.
    This is what makes it truly agentic — not a fixed pipeline.
    """
    selected = []

    situation_lower = situation.lower()

    # Always check guidelines for alerts
    if reading and reading.get("alerts"):
        selected.append("search_clinical_guidelines")

    # Check drug interactions if multiple meds
    meds = patient_profile.get("medications", [])
    if len(meds) >= 2:
        selected.append("check_drug_interactions")

    # Check contraindications for special populations
    conditions = patient_profile.get("conditions", [])
    if any(c.lower() in ["gestational diabetes", "chronic kidney disease stage 3"]
           for c in conditions):
        selected.append("check_contraindications")
    if patient_profile.get("age", 0) > 65:
        selected.append("check_contraindications")
    if patient_profile.get("allergies"):
        selected.append("check_contraindications")

    # Calculate risk scores for meaningful situations
    if "elevated" in situation_lower or "crisis" in situation_lower or "hyper" in situation_lower:
        selected.append("calculate_risk_scores")

    # Trend analysis when data is available
    if reading and reading.get("tick", 0) > 5:
        selected.append("analyze_vital_trends")

    # Always include guidelines
    if "search_clinical_guidelines" not in selected:
        selected.append("search_clinical_guidelines")

    return list(set(selected))  # Deduplicate


def execute_tools(
    tool_names: List[str],
    patient_profile: dict,
    reading: dict = None,
    readings_history: List[dict] = None,
    proposed_action: str = "",
) -> List[Dict[str, Any]]:
    """Execute the selected tools and return all results."""
    results = []

    for name in tool_names:
        if name not in TOOL_REGISTRY:
            continue

        tool_func = TOOL_REGISTRY[name]["function"]
        try:
            if name == "check_drug_interactions":
                result = tool_func(medications=patient_profile.get("medications", []))
            elif name == "calculate_risk_scores":
                glucose_hist = [r.get("glucose_mgdl", 0) for r in (readings_history or []) if r.get("glucose_mgdl")]
                result = tool_func(
                    glucose_history=glucose_hist[-100:],
                    systolic_bp=reading.get("systolic_bp", 0) if reading else 0,
                    age=patient_profile.get("age", 0),
                    conditions=patient_profile.get("conditions", []),
                )
            elif name == "check_contraindications":
                result = tool_func(
                    allergies=patient_profile.get("allergies", []),
                    conditions=patient_profile.get("conditions", []),
                    age=patient_profile.get("age", 0),
                    proposed_action=proposed_action,
                )
            elif name == "search_clinical_guidelines":
                conditions = patient_profile.get("conditions", [])
                result = tool_func(
                    condition=" ".join(conditions),
                    query=reading.get("event", "") if reading else "",
                )
            elif name == "analyze_vital_trends":
                result = tool_func(readings_history=readings_history or [])
            else:
                result = tool_func()

            results.append(result)
        except Exception as e:
            results.append({"tool": name, "error": str(e)})

    return results


def format_tool_results(results: List[Dict[str, Any]]) -> str:
    """Format tool results into a string for injecting into the LLM prompt."""
    parts = []
    for r in results:
        tool_name = r.get("tool", "unknown")
        parts.append(f"\n--- TOOL: {tool_name} ---")
        for key, val in r.items():
            if key == "tool":
                continue
            if isinstance(val, list) and val:
                parts.append(f"  {key}:")
                for item in val[:5]:
                    if isinstance(item, dict):
                        parts.append(f"    - {json.dumps(item)}")
                    else:
                        parts.append(f"    - {item}")
            elif isinstance(val, dict):
                parts.append(f"  {key}: {json.dumps(val, indent=2)}")
            else:
                parts.append(f"  {key}: {val}")
    return "\n".join(parts)
