FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# quality.py is imported by main.py (hallucination guard) -- it must ship
# with it or the service dies at import. Tests and the benchmark harness
# deliberately stay out of the image.
COPY main.py quality.py ./

# Bake the model into the image at build time so pod startup doesn't
# depend on network access to Hugging Face -- keeps this a budget,
# self-contained deployment for a local cluster.
ARG WHISPER_MODEL=base.en
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')"

EXPOSE 8001

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
