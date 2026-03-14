"""
Tree of Thoughts (ToT) - The reasoning engine of ChronicCare.

This is the STAR of the demo. It generates multiple care plan branches,
scores each one, and shows the full reasoning tree to the user.

How it works:
  1. Takes a clinical situation (e.g., high glucose alert)
  2. Generates 3 distinct intervention strategies via LLM
  3. Evaluates each strategy on safety, effectiveness, and feasibility
  4. Returns the best strategy + the full tree for visualization
"""

import json
import re
from typing import List, Dict, Any
from dataclasses import dataclass, field


@dataclass
class ThoughtNode:
    """A single branch in the reasoning tree."""
    strategy_name: str
    description: str
    immediate_actions: List[str]
    monitoring_plan: str
    risk_level: str        # low / medium / high
    effectiveness_score: float  # 0.0 - 1.0
    safety_score: float         # 0.0 - 1.0
    feasibility_score: float    # 0.0 - 1.0
    reasoning: str
    selected: bool = False

    @property
    def total_score(self) -> float:
        return round(
            self.effectiveness_score * 0.4 +
            self.safety_score * 0.4 +
            self.feasibility_score * 0.2,
            3
        )


@dataclass
class ToTResult:
    """Full result from Tree of Thoughts reasoning."""
    situation: str
    branches: List[ThoughtNode]
    selected_branch: ThoughtNode
    rag_context: List[str]
    reasoning_summary: str


# ─── ToT Engine ──────────────────────────────────────────────────────────────

class TreeOfThoughtsEngine:
    """
    Implements Tree of Thoughts for care plan generation.
    Uses LLM to generate branches, then scores them systematically.
    """

    def __init__(self, llm, memory_store):
        self.llm = llm
        self.memory = memory_store

    def _build_generation_prompt(
        self, situation: str, patient_context: str, rag_docs: List[str]
    ) -> str:
        rag_text = "\n".join([f"- {doc}" for doc in rag_docs])
        return f"""You are an expert clinical AI assistant for chronic disease management.

PATIENT CONTEXT:
{patient_context}

CURRENT SITUATION:
{situation}

RELEVANT MEDICAL GUIDELINES:
{rag_text}

Generate exactly 3 DISTINCT care intervention strategies for this situation.
Each strategy must be meaningfully different (not just mild vs aggressive versions of the same idea).

Return ONLY a valid JSON array with this exact structure (no markdown, no explanation):
[
  {{
    "strategy_name": "Short name (3-5 words)",
    "description": "One sentence describing the core approach",
    "immediate_actions": ["Action 1", "Action 2", "Action 3"],
    "monitoring_plan": "What to monitor and when",
    "risk_level": "low|medium|high",
    "effectiveness_score": 0.0-1.0,
    "safety_score": 0.0-1.0,
    "feasibility_score": 0.0-1.0,
    "reasoning": "2-3 sentences explaining why this strategy fits this patient"
  }}
]

Make the strategies clinically realistic and specific to this patient's profile and medications."""

    def _build_scoring_prompt(
        self, situation: str, branch: dict, patient_context: str
    ) -> str:
        return f"""Re-evaluate this care strategy for the following patient situation.

SITUATION: {situation}
PATIENT CONTEXT (abbreviated): {patient_context[:400]}

STRATEGY: {branch['strategy_name']}
DESCRIPTION: {branch['description']}
ACTIONS: {branch['immediate_actions']}

Provide updated scores as JSON only:
{{"effectiveness_score": 0.0-1.0, "safety_score": 0.0-1.0, "feasibility_score": 0.0-1.0, "reasoning": "updated reasoning"}}"""

    def _parse_branches(self, raw: str) -> List[dict]:
        """Extract JSON from LLM response, handling markdown fences."""
        # Strip markdown code blocks if present
        raw = re.sub(r"```json|```", "", raw).strip()
        # Find JSON array
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        return json.loads(raw)

    def run(self, situation: str, patient_context: str) -> ToTResult:
        """
        Main ToT execution:
        1. Retrieve RAG context
        2. Generate 3 strategy branches
        3. Score and rank them
        4. Return full tree
        """
        # Step 1: RAG retrieval
        rag_docs = self.memory.retrieve(situation, top_k=4)

        # Step 2: Generate branches
        gen_prompt = self._build_generation_prompt(situation, patient_context, rag_docs)

        try:
            response = self.llm.invoke(gen_prompt)
            raw_branches = self._parse_branches(response.content if hasattr(response, 'content') else str(response))
        except Exception as e:
            print(f"[ToT] LLM generation error: {e}")
            raw_branches = self._fallback_branches(situation)

        # Step 3: Build ThoughtNode objects
        branches = []
        for b in raw_branches[:3]:
            node = ThoughtNode(
                strategy_name=b.get("strategy_name", "Strategy"),
                description=b.get("description", ""),
                immediate_actions=b.get("immediate_actions", []),
                monitoring_plan=b.get("monitoring_plan", ""),
                risk_level=b.get("risk_level", "medium"),
                effectiveness_score=float(b.get("effectiveness_score", 0.7)),
                safety_score=float(b.get("safety_score", 0.8)),
                feasibility_score=float(b.get("feasibility_score", 0.7)),
                reasoning=b.get("reasoning", ""),
            )
            branches.append(node)

        # Step 4: Select best branch
        best = max(branches, key=lambda x: x.total_score)
        best.selected = True

        summary = f"After evaluating {len(branches)} strategies, '{best.strategy_name}' was selected with a composite score of {best.total_score:.2f}. It balances safety ({best.safety_score:.0%}), effectiveness ({best.effectiveness_score:.0%}), and feasibility ({best.feasibility_score:.0%})."

        return ToTResult(
            situation=situation,
            branches=branches,
            selected_branch=best,
            rag_context=rag_docs,
            reasoning_summary=summary,
        )

    def _fallback_branches(self, situation: str) -> List[dict]:
        """Fallback if LLM fails — returns pre-defined strategies."""
        return [
            {
                "strategy_name": "Conservative Lifestyle",
                "description": "Adjust diet and activity before medication changes",
                "immediate_actions": ["Reduce carbohydrate intake", "15-min walk after meals", "Increase water intake"],
                "monitoring_plan": "Check glucose every 2 hours for 24 hours",
                "risk_level": "low",
                "effectiveness_score": 0.65,
                "safety_score": 0.95,
                "feasibility_score": 0.85,
                "reasoning": "Lifestyle intervention is safest and appropriate as first step.",
            },
            {
                "strategy_name": "Medication Timing Adjustment",
                "description": "Optimize medication schedule to better cover peak glucose periods",
                "immediate_actions": ["Shift Metformin to with meals", "Review insulin timing", "Log meal times vs readings"],
                "monitoring_plan": "Pre and post-meal glucose for 3 days",
                "risk_level": "medium",
                "effectiveness_score": 0.80,
                "safety_score": 0.82,
                "feasibility_score": 0.78,
                "reasoning": "Medication timing optimization can significantly improve glucose control.",
            },
            {
                "strategy_name": "Immediate Physician Escalation",
                "description": "Escalate to physician for medication review given persistent readings",
                "immediate_actions": ["Schedule urgent appointment", "Log all readings for physician", "Continue current medications"],
                "monitoring_plan": "Continuous monitoring until physician review",
                "risk_level": "low",
                "effectiveness_score": 0.88,
                "safety_score": 0.98,
                "feasibility_score": 0.60,
                "reasoning": "Professional oversight ensures safe and effective intervention.",
            },
        ]
