FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

# Bake the voice model into the image at build time, same rationale as
# the STT service -- self-contained, no runtime dependency on external
# hosts for a budget local-cluster deployment.
ARG PIPER_VOICE=en_US-lessac-medium
ENV PIPER_VOICE=${PIPER_VOICE}
ENV PIPER_VOICE_DIR=/app/voices
RUN mkdir -p /app/voices \
    && python -m piper.download_voices ${PIPER_VOICE} --data-dir /app/voices

EXPOSE 8002

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
