"""Quick test to verify all new modules load correctly."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 50)
print("Testing ChronicCare Planner Upgrades")
print("=" * 50)

# Test 1: PIMA Dataset
print("\n1. PIMA Dataset:")
from iot.clinical_data_engine import load_pima_dataset, get_pima_stats, get_clinical_engine
stats = get_pima_stats()
for k, v in stats.items():
    print(f"   {k}: {v}")

# Test 2: Clinical Engine with real data
print("\n2. Clinical Data Engine (PIMA-backed):")
engine = get_clinical_engine("P001")
reading = engine.get_reading()
print(f"   Glucose: {reading['glucose_mgdl']} mg/dL")
print(f"   BP: {reading['systolic_bp']}/{reading['diastolic_bp']} mmHg")
print(f"   Data source: {reading['data_source']}")
print(f"   PIMA cohort: {reading['pima_cohort_size']} real patients")

# Test 3: Clinical Tools
print("\n3. Clinical Tools:")
from agent.tools import TOOL_REGISTRY, select_tools, execute_tools
print(f"   {len(TOOL_REGISTRY)} tools registered:")
for name, tool in TOOL_REGISTRY.items():
    print(f"     - {name}")

# Test 4: Tool Execution
print("\n4. Tool Execution (autonomous selection):")
from memory.patient_profile import DEFAULT_PROFILES
profile = DEFAULT_PROFILES.get("P001", {})
selected = select_tools("elevated glucose at 200 mg/dL", profile, reading)
print(f"   Tools selected for 'elevated glucose': {selected}")
results = execute_tools(selected, profile, reading=reading)
for r in results:
    print(f"   Tool: {r.get('tool')} - OK")

# Test 5: Autonomous Monitor
print("\n5. Autonomous Monitor:")
from agent.autonomous_monitor import AutonomousMonitor
monitor = AutonomousMonitor("P001")
for i in range(5):
    r = engine.get_reading()
    decision = monitor.feed_reading(r)
    status = "INTERVENE" if decision["should_intervene"] else "watching"
    print(f"   Tick {i+1}: glucose={r['glucose_mgdl']:.0f}, BP={r['systolic_bp']:.0f} -> {status}")

# Test 6: Fine-tuning data
print("\n6. Fine-Tuning Data:")
from finetune.train import MEDICAL_QA_DATASET, generate_training_data
path = generate_training_data()
print(f"   {len(MEDICAL_QA_DATASET)} training examples")
print(f"   Saved to: {path}")

print("\n" + "=" * 50)
print("ALL TESTS PASSED ✓")
print("=" * 50)
