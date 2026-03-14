import os
import sys
import json
import random
import pandas as pd

# Path setups
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from iot.clinical_data_engine import load_pima_dataset

DATA_PATH = os.path.join(BASE_DIR, "data", "patient_profiles.json")

def generate_profiles(n=16):
    df = load_pima_dataset()
    if df.empty:
        print("PIMA data not found.")
        return
    
    # Load existing profiles
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r") as f:
            profiles = json.load(f)
    else:
        profiles = {}
        
    start_idx = len(profiles) + 1
    
    INDIAN_NAMES_F = ["Aadhya", "Ananya", "Diya", "Ishani", "Kavya", "Meera", "Nisha", "Pooja", "Riya", "Sana",
                      "Shreya", "Simran", "Tanvi", "Vedika", "Zara", "Aisha", "Bhavna", "Charvi", "Deepa", "Ekta",
                      "Fatima", "Gauri", "Hina", "Isha", "Jiya", "Kiara", "Lata", "Mansi", "Nandini", "Osheen"]
    LAST_NAMES = ["Sharma", "Patel", "Singh", "Kumar", "Gupta", "Reddy", "Mehta", "Joshi", "Rao", "Nair",
                  "Iyer", "Chatterjee", "Banerjee", "Mishra", "Malhotra", "Kapoor", "Verma", "Saxena", "Das", "Bose"]
    
    # Sample n patients from PIMA
    sample = df.sample(n, random_state=42)
    
    for idx, (_, row) in enumerate(sample.iterrows()):
        pid = f"P{start_idx + idx:03d}"
        
        age = int(row["Age"])
        glucose = float(row["Glucose"]) if pd.notna(row["Glucose"]) else 120.0
        bp = float(row["BloodPressure"]) if pd.notna(row["BloodPressure"]) else 72.0
        bmi = float(row["BMI"]) if pd.notna(row["BMI"]) else 30.0
        outcome = int(row["Outcome"])
        
        name = random.choice(INDIAN_NAMES_F) + " " + random.choice(LAST_NAMES)
        
        conditions = []
        medications = []
        if outcome == 1:
            conditions.append("Type 2 Diabetes")
            medications.append({"name": "Metformin", "dose": "500mg", "frequency": "twice daily"})
        else:
            conditions.append("Prediabetes" if glucose > 100 else "Healthy")
            
        if bp > 80:
            conditions.append("Hypertension")
            medications.append({"name": "Amlodipine", "dose": "5mg", "frequency": "once daily"})
            
        if bmi > 35:
            conditions.append("Obesity")
            
        # Target glucose bounds
        target_g_min = 70.0
        target_g_max = 130.0 if outcome == 1 else 110.0
        
        profile = {
            "id": pid,
            "name": name,
            "age": age,
            "gender": "Female",
            "conditions": conditions,
            "medications": medications,
            "allergies": [],
            "baseline_glucose": glucose,
            "baseline_diastolic": bp,
            "baseline_systolic": bp + 40 + random.uniform(-10, 10),
            "baseline_hr": random.uniform(65, 85),
            "target_glucose_min": target_g_min,
            "target_glucose_max": target_g_max,
            "target_bp_systolic": 130 if bp > 80 else 120,
            "target_bp_diastolic": 80,
            "lifestyle": {
                "diet": "Standard" if outcome == 0 else "Diabetic portion control",
                "exercise": "Moderate activity",
                "occupation": "Various",
                "stress_level": "Moderate"
            },
            "care_history": [],
            "reflexion_notes": []
        }
        profiles[pid] = profile
        
    with open(DATA_PATH, "w") as f:
        json.dump(profiles, f, indent=2)
        
    print(f"Generated {n} profiles based on PIMA dataset. Total profiles: {len(profiles)}")

if __name__ == "__main__":
    generate_profiles(16)
