"""
Fine-Tuning Module — Create YOUR OWN Medical LLM

This module fine-tunes a small base model (TinyLlama 1.1B) on medical Q&A data
to create a custom "ChronicCare-LLM" that you can genuinely say you built.

WHAT THIS DOES:
  Takes a general-purpose LLM → Fine-tunes on medical data → Creates YOUR model

HOW TO RUN:
  Option A: Google Colab (recommended — free GPU)
    1. Upload this file to Colab
    2. Run the cells below
    3. Download the model and load it via Ollama

  Option B: Local (needs NVIDIA GPU with 8GB+ VRAM)
    python finetune/train.py

WHAT YOU GET:
  A custom model that knows medical terminology, clinical guidelines,
  and chronic care management — trained on YOUR data.
"""

import json
import os
from typing import List, Dict


# ─── Medical Training Data ────────────────────────────────────────────────────
# This is what makes YOUR model unique — domain-specific training data

MEDICAL_QA_DATASET = [
    # Diabetes management
    {
        "instruction": "A type 2 diabetes patient has a fasting glucose of 185 mg/dL. What should be recommended?",
        "output": "Fasting glucose of 185 mg/dL is above the ADA target of 80-130 mg/dL. Recommendations: 1) Review medication adherence - ensure Metformin is taken consistently, 2) Assess dietary intake from previous evening - late meals can elevate fasting glucose, 3) Consider dawn phenomenon assessment with CGM data, 4) If persistent >180 mg/dL, escalate to physician for medication adjustment. Monitor closely for the next 48 hours."
    },
    {
        "instruction": "Patient with Type 2 Diabetes presents with glucose 72 mg/dL and symptoms of shakiness. What actions should be taken?",
        "output": "Glucose 72 mg/dL with symptoms indicates Level 1 hypoglycemia (54-70 mg/dL is Level 2). Immediate actions: 1) Apply 15-15 Rule: consume 15g fast-acting carbohydrate (glucose tablets, 4oz juice, or 3-4 glucose gummies), 2) Recheck glucose after 15 minutes, 3) If still below 80, repeat treatment, 4) Once normalized, eat a balanced snack with protein to prevent recurrence, 5) Document the episode and review medication timing — particularly insulin or sulfonylurea doses."
    },
    {
        "instruction": "What is the target HbA1c for most adults with Type 2 Diabetes according to ADA guidelines?",
        "output": "According to ADA Standards of Care 2024: Target HbA1c <7.0% for most non-pregnant adults with diabetes. Individualized targets: <6.5% for patients with short diabetes duration and no significant CVD (if achievable without significant hypoglycemia), <8.0% for elderly patients, those with limited life expectancy, extensive comorbidities, or history of severe hypoglycemia. The key principle is individualization based on patient factors."
    },
    {
        "instruction": "A patient with diabetes and hypertension has BP 156/95 mmHg. What is the approach?",
        "output": "BP 156/95 mmHg is Stage 2 hypertension (>140/90). For a patient with diabetes: 1) Target: <130/80 mmHg per ADA/AHA guidelines, 2) Lifestyle: DASH diet, sodium <2300mg/day, 150min/week exercise, weight loss if overweight, 3) Pharmacotherapy: First-line is ACE inhibitor (e.g., Lisinopril) or ARB — these also provide renal protection in diabetes, 4) If on ACE/ARB and still elevated, add calcium channel blocker (Amlodipine) or thiazide diuretic, 5) Home BP monitoring twice daily for 1 week to confirm consistent elevation."
    },
    {
        "instruction": "Explain the dawn phenomenon and how to manage it.",
        "output": "Dawn phenomenon is a natural rise in blood glucose between 4-8 AM caused by cortisol and growth hormone release during sleep. It affects 50%+ of diabetic patients. Management: 1) Avoid high-carb snacks before bed, 2) Time basal insulin appropriately — NPH at bedtime or adjust long-acting insulin timing, 3) If on insulin pump, increase basal rate 2-3 hours before dawn surge, 4) Light evening exercise (walking after dinner) can help, 5) Differentiate from Somogyi effect (rebound hyperglycemia after nighttime hypoglycemia) — check 3 AM glucose to distinguish."
    },
    # Hypertension specifics
    {
        "instruction": "A patient's BP is consistently 145/92 despite Lisinopril 10mg. What next steps?",
        "output": "Persistent hypertension despite ACE inhibitor indicates need for optimization: 1) First, verify adherence and proper measurement technique, 2) Check for white coat hypertension with home BP monitoring or ABPM, 3) If genuinely uncontrolled: increase Lisinopril to 20mg OR add second agent — Amlodipine 5mg is preferred addition (different mechanism), 4) Reinforce lifestyle: DASH diet, sodium restriction, exercise, 5) Order basic metabolic panel and check renal function (Cr, K+) before dose increase, 6) Follow-up in 2-4 weeks."
    },
    {
        "instruction": "What are the signs of a hypertensive crisis and when to seek emergency care?",
        "output": "Hypertensive crisis: BP >180/120 mmHg. Two categories: 1) Hypertensive URGENCY (no organ damage): severely elevated BP without symptoms. Can be managed with oral medications over 24-48 hours. 2) Hypertensive EMERGENCY (with organ damage): BP >180/120 WITH headache, chest pain, shortness of breath, visual changes, altered consciousness, or back pain. Requires IMMEDIATE emergency department evaluation and IV antihypertensives. Signs of end-organ damage include: retinal hemorrhages, papilledema, acute kidney injury, pulmonary edema, aortic dissection."
    },
    # CKD + Diabetes
    {
        "instruction": "How does Chronic Kidney Disease affect diabetes management?",
        "output": "CKD significantly impacts diabetes management: 1) Insulin clearance decreases as eGFR declines — hypoglycemia risk increases, reduce insulin doses 25-50% when eGFR <30, 2) Metformin: adjust dose when eGFR 30-45, discontinue if <30, 3) HbA1c target should be relaxed to <8% in advanced CKD to avoid dangerous hypoglycemia, 4) SGLT2 inhibitors (Dapagliflozin, Empagliflozin) provide renal protection — consider if eGFR >20, 5) Avoid NSAIDs (nephrotoxic), 6) Monitor potassium closely when using ACE/ARB + insulin, 7) Dietary protein restriction (0.8g/kg/day) to slow CKD progression."
    },
    # Gestational Diabetes
    {
        "instruction": "What are the glucose targets for Gestational Diabetes?",
        "output": "Gestational Diabetes targets are STRICTER than regular diabetes per ACOG guidelines: Fasting: <95 mg/dL, 1-hour post-meal: <140 mg/dL, 2-hour post-meal: <120 mg/dL. Management: 1) Medical nutrition therapy — 3 meals + 2-3 snacks, 30-40% carbohydrate, 2) Monitor glucose 4x daily (fasting + 1h post each meal), 3) First-line pharmacotherapy: Insulin (NOT metformin — safety concerns), 4) Avoid ACE inhibitors, ARBs, and statins during pregnancy, 5) Moderate exercise (walking, prenatal yoga) 30 min/day. Postpartum: screen for T2D at 4-12 weeks."
    },
    # Lifestyle
    {
        "instruction": "What dietary advice should be given to a patient with diabetes and hypertension?",
        "output": "Combined diabetes + hypertension diet: 1) COMBINE Mediterranean diet + DASH approach: high in vegetables, fruits, whole grains, lean protein, healthy fats (olive oil, nuts), 2) Carbohydrate: 45-60g per meal, focus on low-glycemic-index foods, pair with protein/fat to slow absorption, 3) Sodium: <2300mg/day (ideally <1500mg), 4) Potassium-rich foods (bananas, spinach, sweet potato) — helps lower BP, 5) Limit processed foods, added sugars, saturated fats, 6) Meal timing: regular meals every 4-5 hours to prevent glucose swings, 7) Alcohol: limit to 1 drink/day (women) or 2/day (men) — alcohol can cause delayed hypoglycemia."
    },
    {
        "instruction": "What exercise plan is safe for an elderly diabetic patient with hypertension?",
        "output": "Exercise for elderly diabetic with hypertension: 1) Aerobic: 150 min/week moderate intensity — walking is ideal (30 min × 5 days), start with 10 min and gradually increase, 2) Resistance: light weights or resistance bands 2-3x/week for muscle preservation, 3) Balance exercises: tai chi or yoga to prevent falls, 4) Precautions: check glucose before exercise — avoid if <100 or >300 mg/dL, carry fast-acting glucose, 5) Avoid: heavy lifting (raises BP acutely), exercising in extreme heat, 6) Best timing: 1-2 hours after meals (post-prandial walking lowers glucose peaks), 7) Always wear appropriate footwear — diabetic neuropathy increases foot injury risk."
    },
    # Agent reasoning
    {
        "instruction": "Given a patient with glucose 210 mg/dL and BP 148/92, generate three care strategies.",
        "output": "Strategy 1 — Conservative Lifestyle: Immediate post-meal walk (15 min), increase water intake, reduce next meal's carb portion. Monitor glucose every 2 hours. Low risk, moderate effectiveness. Strategy 2 — Medication Timing Optimization: Review Metformin timing — take 30 min before meals for better absorption, check if evening dose was missed. Pre-meal glucose logs for 48 hours. Medium risk, high effectiveness. Strategy 3 — Physician Escalation: Schedule appointment within 48 hours for medication review. Both glucose and BP simultaneously elevated suggests current regimen is insufficient. Bring 7-day glucose log. Low risk, highest long-term effectiveness."
    },
    {
        "instruction": "A patient's glucose dropped from 145 to 68 mg/dL in 2 hours. What should the agent recommend?",
        "output": "Rapid glucose drop of 77 mg/dL in 2 hours is concerning. The rate of change (>40 mg/dL/hour) suggests: 1) IMMEDIATE: Apply 15-15 Rule — 15g fast-acting carbs NOW, 2) Investigate cause: Was insulin recently taken? Did patient exercise? Was a meal skipped? 3) If on sulfonylurea + insulin, this combination may be causing excessive glucose lowering, 4) Set alert for re-check in 15 minutes, 5) If glucose doesn't recover >80 within 30 minutes, recommend seeking medical attention, 6) Reflexion note: Flag this patient for insulin dose review at next physician visit."
    },
]


# ─── Data Formatter ───────────────────────────────────────────────────────────

def format_for_training(dataset: List[Dict], output_path: str = "data/training_data.jsonl"):
    """Format medical Q&A into training-ready JSONL with Alpaca format."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    formatted = []
    for item in dataset:
        # Alpaca format: instruction + output
        entry = {
            "instruction": item["instruction"],
            "input": "",  # No additional input needed
            "output": item["output"],
        }
        formatted.append(entry)

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in formatted:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"✓ Saved {len(formatted)} training examples to {output_path}")
    return output_path


# ─── Fine-Tuning Script ──────────────────────────────────────────────────────

COLAB_NOTEBOOK_CODE = '''
# ============================================
# ChronicCare-LLM: Fine-Tune Your Own Medical Model
# ============================================
# Run this in Google Colab (free GPU)
# Runtime → Change runtime type → T4 GPU
# ============================================

# Step 1: Install dependencies
!pip install unsloth transformers trl datasets peft bitsandbytes accelerate -q

# Step 2: Load base model with QLoRA (memory-efficient fine-tuning)
from unsloth import FastLanguageModel
import torch

model_name = "unsloth/tinyllama-bnb-4bit"  # 1.1B params, runs on free Colab
max_seq_length = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    load_in_4bit=True,  # QLoRA: 4-bit quantization
)

# Step 3: Add LoRA adapters (we only train ~1% of parameters)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

# Step 4: Load our medical training data
from datasets import load_dataset
dataset = load_dataset("json", data_files="training_data.jsonl", split="train")

# Format into chat template
alpaca_prompt = """Below is an instruction about chronic disease management.
Write a clinically accurate, evidence-based response.

### Instruction:
{}

### Response:
{}"""

def format_prompts(examples):
    texts = []
    for instruction, output in zip(examples["instruction"], examples["output"]):
        text = alpaca_prompt.format(instruction, output) + tokenizer.eos_token
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(format_prompts, batched=True)

# Step 5: Train
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=60,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        output_dir="chroniccare-llm-output",
    ),
)

trainer.train()

# Step 6: Save the model
model.save_pretrained("chroniccare-llm")
tokenizer.save_pretrained("chroniccare-llm")
print("✓ Model saved to chroniccare-llm/")

# Step 7: Export to GGUF for Ollama
# This creates an Ollama-compatible model file
model.save_pretrained_gguf("chroniccare-llm-gguf", tokenizer, quantization_method="q4_k_m")
print("✓ GGUF model saved — ready for Ollama!")

# Step 8: Test it
FastLanguageModel.for_inference(model)
inputs = tokenizer(
    alpaca_prompt.format(
        "A type 2 diabetes patient has fasting glucose 195 mg/dL and BP 150/95. What care strategy?",
        ""
    ),
    return_tensors="pt"
).to("cuda")

output = model.generate(**inputs, max_new_tokens=256, temperature=0.3)
print(tokenizer.decode(output[0], skip_special_tokens=True))
'''


def fetch_huggingface_data(num_samples=500):
    """Fetch additional medical Q&A from Hugging Face to increase training size."""
    try:
        from datasets import load_dataset
        print(f"Fetching up to {num_samples} additional medical samples from HuggingFace...")
        
        # We use medalpaca's medical flashcards which provide great Q&A pairs
        ds = load_dataset('medalpaca/medical_meadow_medical_flashcards', split='train')
        
        # Filter for relevant chronic care topics
        keywords = ['diabetes', 'hypertension', 'blood pressure', 'glucose', 'insulin', 'ckd']
        relevant = ds.filter(lambda x: any(term in x['input'].lower() for term in keywords))
        
        hf_data = []
        for i, item in enumerate(relevant):
            if i >= num_samples:
                break
            hf_data.append({
                "instruction": item['input'],
                "output": item['output']
            })
            
        print(f"Successfully pulled {len(hf_data)} extra training examples.")
        return hf_data
    except ImportError:
        print("Note: The 'datasets' library is missing. Run `pip install datasets` to download a larger training set. Using default curated samples only.")
        return []
    except Exception as e:
        print(f"Could not fetch extra HuggingFace data: {e}. Using default curated samples only.")
        return []

def generate_training_data():
    """Generate the training data file with extended samples."""
    combined_dataset = MEDICAL_QA_DATASET.copy()
    combined_dataset.extend(fetch_huggingface_data(500))
    
    # Update the dataset length in the colab notebook code for accuracy
    global COLAB_NOTEBOOK_CODE
    COLAB_NOTEBOOK_CODE = COLAB_NOTEBOOK_CODE.replace(
        'max_steps=60', 
        f'max_steps={min(300, len(combined_dataset) * 2)}'
    )
    
    output_path = format_for_training(combined_dataset)
    return output_path, len(combined_dataset)



def get_colab_notebook():
    """Return the Colab notebook code."""
    return COLAB_NOTEBOOK_CODE


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ChronicCare-LLM Fine-Tuning Setup")
    print("=" * 60)

    # Generate training data
    path, total_examples = generate_training_data()
    print(f"\n✓ Training data: {path}")
    print(f"  {total_examples} medical Q&A examples")

    # Save Colab notebook code
    colab_path = "finetune/colab_notebook.py"
    os.makedirs("finetune", exist_ok=True)
    with open(colab_path, "w", encoding="utf-8") as f:
        f.write(COLAB_NOTEBOOK_CODE)
    print(f"✓ Colab notebook: {colab_path}")

    print("\n— Next Steps —")
    print("1. Upload training_data.jsonl + colab_notebook.py to Google Colab")
    print("2. Select GPU runtime (T4 is free)")
    print("3. Run all cells")
    print("4. Download the model and load via Ollama")
    print(f"\nTotal training examples: {total_examples}")
