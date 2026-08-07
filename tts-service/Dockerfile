FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

# No model to bake in -- edge-tts calls out to Microsoft's Edge read-aloud
# service at synthesis time, so this pod needs outbound network access
# (unlike stt-service, which is fully self-contained).
ENV TTS_VOICE=en-IN-NeerjaNeural

EXPOSE 8002

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
