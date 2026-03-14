#!/bin/bash

# Start Ollama service in the background
echo "Starting Ollama..."
ollama serve &
OLLAMA_PID=$!

# Wait for Ollama to actually spin up
sleep 5

# Create the internal model mapping from the .gguf file using our Modelfile
echo "Creating the chroniccare-llm within Ollama..."
ollama create chroniccare-llm -f Modelfile

# Start FastAPI backend (bound to 0.0.0.0 and port 7860 for Hugging Face)
echo "Starting FastAPI Server..."
python -m uvicorn backend.server:app --host 0.0.0.0 --port 7860

# Wait on the ollama process just in case
wait $OLLAMA_PID
