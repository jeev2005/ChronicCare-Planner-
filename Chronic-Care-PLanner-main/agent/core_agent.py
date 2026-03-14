"""
Core Agent - The orchestration hub of ChronicCare.

Wires together: LLM + RAG + Tree of Thoughts + Reflexion
Uses LangChain with Ollama (local Mistral 7B) for zero API cost.

SETUP: Install Ollama and pull the model:
  curl -fsSL https://ollama.ai/install.sh | sh
  ollama pull mistral
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_ollama.llms import OllamaLLM
from langchain_core.messages import HumanMessage, SystemMessage
from typing import Dict, Any, Optional, Callable

from memory.milvus_store import get_memory_store
from memory.patient_profile import PatientProfileManager
from agent.tree_of_thoughts import TreeOfThoughtsEngine, ToTResult
from agent.reflexion import ReflexionEngine, ReflexionReport
from agent.tools import select_tools, execute_tools, format_tool_results, TOOL_REGISTRY


# ─── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are ChronicCare AI, an expert clinical assistant specializing in 
long-term management of diabetes and hypertension. You provide evidence-based, 
personalized care recommendations. You are cautious, empathetic, and always 
prioritize patient safety. You acknowledge uncertainty and recommend physician 
consultation for critical situations. You never prescribe medications — you 
recommend lifestyle, monitoring, and when to seek professional help."""


# ─── ChronicCare Agent ───────────────────────────────────────────────────────

class ChronicCareAgent:
    """
    Main agent that responds to health events using ToT + RAG + Reflexion + Tool-Calling.
    
    The agent AUTONOMOUSLY selects which clinical tools to use based on the situation.
    This makes it a true agentic system — not just a fixed pipeline.
    """

    def __init__(
        self,
        model_name: str = "chroniccare-llm",
        patient_id: str = "P001",
        on_step: Optional[Callable] = None,  # Callback for UI streaming
    ):
        self.patient_id = patient_id
        self.on_step = on_step  # Called with status updates during reasoning

        # Initialize LLM
        self._log("Initializing LLM...")
        self.llm = OllamaLLM(
            model=model_name,
            temperature=0.3,
            num_predict=256,
        )

        # Initialize components
        self._log("Loading memory store...")
        self.memory = get_memory_store()

        self._log("Loading patient profiles...")
        self.profile_manager = PatientProfileManager()

        self._log("Initializing Tree of Thoughts engine...")
        self.tot_engine = TreeOfThoughtsEngine(self.llm, self.memory)

        self._log("Initializing Reflexion engine...")
        self.reflexion_engine = ReflexionEngine(self.llm, self.profile_manager)

        self._log("Agent ready ✓")

    def _log(self, message: str):
        """Send status update to UI callback if available."""
        print(f"[Agent] {message}")
        if self.on_step:
            self.on_step(message)

    def analyze_situation(self, reading: dict) -> str:
        """
        Convert a raw IoT reading into a clinical situation description.
        """
        parts = []
        glucose = reading.get("glucose_mgdl", 0)
        systolic = reading.get("systolic_bp", 0)
        diastolic = reading.get("diastolic_bp", 0)
        hr = reading.get("heart_rate", 0)

        if glucose > 250:
            parts.append(f"severe hyperglycemia with glucose at {glucose} mg/dL")
        elif glucose > 180:
            parts.append(f"elevated glucose at {glucose} mg/dL (above target)")
        elif glucose < 70:
            parts.append(f"hypoglycemia with glucose at {glucose} mg/dL")

        if systolic > 180:
            parts.append(f"hypertensive crisis with BP {systolic}/{diastolic} mmHg")
        elif systolic > 140:
            parts.append(f"elevated blood pressure at {systolic}/{diastolic} mmHg")

        if hr > 120:
            parts.append(f"tachycardia at {hr} bpm")

        if not parts:
            return f"Routine monitoring: glucose {glucose} mg/dL, BP {systolic}/{diastolic} mmHg, HR {hr} bpm"

        event = reading.get("event", "unknown")
        situation = f"Patient presenting with {' and '.join(parts)}. Current event context: {event}."
        return situation

    def respond_to_event(self, reading: dict, readings_history: list = None) -> Dict[str, Any]:
        """
        Main agentic response pipeline:
        1. Analyze situation
        2. Autonomously select & execute clinical tools
        3. Run Tree of Thoughts with tool context
        4. Generate care summary
        """
        situation = self.analyze_situation(reading)
        patient_context = self.profile_manager.get_context_string(self.patient_id)
        patient_profile = self.profile_manager.get_profile(self.patient_id) or {}

        # ── Step 1: Autonomous Tool Selection ──
        self._log("Selecting clinical tools...")
        selected_tool_names = select_tools(situation, patient_profile, reading)
        self._log(f"Tools selected: {', '.join(selected_tool_names)}")

        # ── Step 2: Execute Tools ──
        tool_results = execute_tools(
            selected_tool_names,
            patient_profile,
            reading=reading,
            readings_history=readings_history or [],
        )
        tool_context = format_tool_results(tool_results)
        self._log(f"Executed {len(tool_results)} tools")

        # Only run full ToT for meaningful situations
        is_alert = len(reading.get("alerts", [])) > 0

        if is_alert:
            self._log("Alert detected — starting Tree of Thoughts analysis...")
            # Inject tool context into patient context for the ToT engine
            enriched_context = f"{patient_context}\n\n--- TOOL ANALYSIS RESULTS ---\n{tool_context}"
            tot_result = self.tot_engine.run(situation, enriched_context)
            self._log(f"Generated {len(tot_result.branches)} strategy branches")
            self._log(f"Selected: {tot_result.selected_branch.strategy_name}")

            # Log to patient history
            self.profile_manager.add_care_event(
                self.patient_id,
                situation,
                f"{tot_result.selected_branch.strategy_name}: " +
                ", ".join(tot_result.selected_branch.immediate_actions[:2])
            )

            # Quick natural language response
            self._log("Generating care summary...")
            quick_response = self._generate_summary(situation, tot_result, patient_context)
        else:
            self._log("Normal readings — no intervention needed")
            tot_result = None
            quick_response = f"Readings within acceptable range. Glucose: {reading['glucose_mgdl']} mg/dL, BP: {reading['systolic_bp']}/{reading['diastolic_bp']} mmHg. Continue current care plan."

        return {
            "situation": situation,
            "tot_result": tot_result,
            "quick_response": quick_response,
            "is_alert": is_alert,
            "reading": reading,
            "tools_used": selected_tool_names,
            "tool_results": tool_results,
        }

    def _generate_summary(self, situation: str, tot_result: ToTResult, patient_context: str) -> str:
        """Generate a concise, readable care recommendation."""
        branch = tot_result.selected_branch
        actions = "\n".join([f"• {a}" for a in branch.immediate_actions])

        prompt_str = f"""Patient situation: {situation}

Strategy: {branch.strategy_name}
Actions: {actions}

Write a brief 2 sentence summary for the doctor."""
        try:
            response = self.llm.invoke(prompt_str)
            return response.strip()
        except Exception as e:
            return f"Alert: {situation}. Recommended approach: {branch.strategy_name}. {branch.description}"

    def run_reflexion(self, care_plan: str, readings_history: list) -> ReflexionReport:
        """Trigger a Reflexion cycle for weekly review."""
        self._log("Starting Reflexion self-evaluation...")
        predicted = "Glucose should return to target range within 48-72 hours with current interventions."
        report = self.reflexion_engine.evaluate(
            self.patient_id, care_plan, predicted, readings_history
        )
        self._log(f"Reflexion complete — performance score: {report.performance_score:.0%}")
        return report

    def chat(self, user_message: str) -> str:
        """Simple Q&A chat about the patient's condition."""
        patient_context = self.profile_manager.get_context_string(self.patient_id)
        rag_docs = self.memory.retrieve(user_message, top_k=3)
        rag_text = "\n".join([f"- {d}" for d in rag_docs])

        prompt_str = f"""Given this patient context: {patient_context}
Given these guidelines: {rag_text}

Answer this question: {user_message}

Do NOT output anything except the specific answer to the question."""
        
        self._log(f"Prompting Chat: {user_message}")
        try:
            response = self.llm.invoke(prompt_str)
            return response.strip()
        except Exception as e:
            return f"I encountered an issue processing your question: {e}. Please try again."
