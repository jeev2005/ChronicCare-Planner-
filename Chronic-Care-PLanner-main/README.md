---
title: ChronicCare Planner
emoji: 🫀
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# 🫀 ChronicCare Planner
### Agentic AI for Long-Term Disease Management

A multi-agent AI system for managing chronic conditions (Type 2 Diabetes, Hypertension) using **Tree of Thoughts**, **RAG**, and **Reflexion** — backed by the real **UCI PIMA Diabetes Dataset**.

## 🌐 Live Demo
**[https://khan0107-chroniccare-planner.hf.space](https://khan0107-chroniccare-planner.hf.space)**

---

## 📁 Repository Notes

> **Note on the Model File:** The fine-tuned LLM model file (`tinyllama.Q4_K_M.gguf`, ~667MB) is intentionally excluded from this GitHub repository via `.gitignore` to save space. The model is hosted alongside the live deployment on Hugging Face Spaces.

## 🏗️ Technical Architecture

This system uses advanced AI techniques orchestrated by LangChain, running entirely on a localized ecosystem without paid API keys:

1. **Tree of Thoughts**: Explores 3 distinct care strategies in parallel, scores them on safety, effectiveness, and feasibility, and selects the optimal path.
2. **Reflexion**: A weekly "self-evaluation" cycle where the agent critiques its own past decisions against new patient data, enabling it to learn and improve over time.
3. **RAG (Retrieval-Augmented Generation)**: Grounds the LLM's recommendations in actual clinical guidelines (ADA, JNC) using lightweight TF-IDF semantic search.
4. **Custom Fine-Tuned LLM**: Uses a custom quantized (GGUF) TinyLlama model fine-tuned specifically on medical Q&A data bridging diabetes and hypertension care.
5. **Real Medical Data**: The Clinical Data Engine grounds its simulations in the actual statistics and distributions from 768 real patients in the **UCI PIMA Indians Diabetes Dataset**, ensuring physiological accuracy.

---

## ⚙️ Running Locally

### Step 1 — Python Environment
```bash
# Create virtual environment
python -m venv venv

# Activate (Mac/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2 — Install Ollama
The AI reasoning engine uses Ollama to run the quantized models locally.
1. Download Ollama from [ollama.com](https://ollama.com)
2. Run `ollama serve` in a separate terminal.

### Step 3 — Load the Model
Download the `tinyllama.Q4_K_M.gguf` file from the Hugging Face Space (or fine-tune your own using the `finetune/` scripts) and place it in the project root. Then create the model in Ollama:
```bash
ollama create chroniccare-llm -f Modelfile
```

### Step 4 — Run the App
```bash
# Start the FastAPI + HTML frontend server
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000
```
Open your browser at **http://localhost:8000**

---

## 📊 Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM** | Custom fine-tuned TinyLlama 1.1B (GGUF via Ollama) |
| **Agent Framework** | LangChain |
| **Reasoning** | Tree of Thoughts, Reflexion |
| **Knowledge Retrieval** | scikit-learn (TF-IDF) + RAG |
| **Data Engine** | UCI PIMA Indians Diabetes Dataset |
| **Backend API** | FastAPI, SSE Streaming, Uvicorn |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript |
| **Deployment** | Docker on Hugging Face Spaces |
