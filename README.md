# Voice Booking Agent

Browser-based voice AI agent for a Bangalore online doctor-appointment-booking
company. LangGraph-orchestrated agent (Claude Haiku 4.5) answers company/FAQ
questions and books appointments through the company's booking API. STT is
self-hosted faster-whisper (CPU, no marginal cost); TTS is Microsoft's free
edge-tts service (no API key, but it's an external call, not self-hosted --
the tts-service pod needs outbound network access). Redis backs the FAQ
semantic cache, TTS audio cache, and LangGraph conversation checkpointer.

See `deploy/k8s` for the Kubernetes topology and the plan document for full
architecture rationale.

## Local dev (fastest loop)

```bash
cp .env.example .env   # fill in ANTHROPIC_API_KEY
docker compose up --build
```

- Frontend: http://localhost:8080
- Gateway: ws://localhost:8000/ws/voice
- Mock booking API (stands in for the real company API): http://localhost:8003

## Backend tests

```bash
cd backend
pip install -e ".[dev]"
pytest
```

`test_semantic_cache.py` downloads a small embedding model on first run
(network required once, then cached) -- everything else runs offline against
`tests/fixtures/mock_booking_api.py`.

## Deploying to minikube/k3s

```bash
minikube start
eval $(minikube docker-env)   # build images straight into the cluster's daemon

docker build -f backend/Dockerfile.gateway -t voice-booking-gateway:local backend/
docker build -f backend/Dockerfile.mock-booking -t voice-booking-mock-booking:local backend/
docker build -t voice-booking-stt:local stt-service/
docker build -t voice-booking-tts:local tts-service/
docker build -t voice-booking-frontend:local frontend/

kubectl apply -f deploy/k8s/namespace.yaml
kubectl apply -f deploy/k8s/configmap-app-config.yaml
# cp the two secret-*.example.yaml files, fill in real values, then:
kubectl apply -f deploy/k8s/secret-anthropic.yaml
kubectl apply -f deploy/k8s/secret-booking-api.yaml
kubectl apply -f deploy/k8s/
kubectl get pods -n voice-booking
```

Open the frontend via `minikube service frontend -n voice-booking`. `getUserMedia`
needs a secure context -- `localhost` access is fine; the raw minikube VM IP
needs TLS (see `deploy/k8s/ingress.yaml`).

## Known open questions before production use

1. **Real booking API contract** -- `backend/app/services/booking_client.py`
   currently assumes a conventional REST shape (see its docstring). Swap in
   the real base URL/auth/endpoint shapes there once available.
2. Whether the frontend should integrate with an existing company login
   session (patient identity) vs. collecting it conversationally.
3. TLS/Ingress setup timing for anything beyond localhost access.
