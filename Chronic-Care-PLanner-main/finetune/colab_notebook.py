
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
        max_steps=300,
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
