FROM python:3.11-slim

# System deps for Ollama
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates zstd && \
    rm -rf /var/lib/apt/lists/*

# Install Ollama binary directly (faster than the full install script)
RUN curl -fsSL https://ollama.com/install.sh | sh

# HF Spaces requires uid 1000
RUN useradd -m -u 1000 user

# Install Python deps AS ROOT first  (so pip can write to /usr/local)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Switch to non-root user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy project files
COPY --chown=user . .

# Make entrypoint executable
RUN chmod +x entrypoint.sh

EXPOSE 7860

CMD ["./entrypoint.sh"]
