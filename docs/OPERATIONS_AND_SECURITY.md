# Operations and Security Guide

This guide describes the current Docker Compose development setup and the checks to run before sharing or deploying an ARCHON instance. It is intentionally explicit about the difference between what the repository configures today and what an operator must harden separately.

## 1. Service topology

The root `docker-compose.yml` defines four services:

| Service | Host port | Container port | Responsibility |
| --- | ---: | ---: | --- |
| `ui-service` | 3000 | 3000 | Next.js user interface |
| `orchestrator-service` | 8000 | 8000 | API/orchestration gateway and Ollama client |
| `rag-service` | 8001 | 8001 | Hybrid retrieval service |
| `ingestion-service` | 8002 | 8002 | Dataset/schema ingestion |

The RAG service calls ingestion at `http://ingestion-service:8002`. The orchestrator calls the RAG and ingestion services over the Compose network and reaches Ollama through `host.docker.internal:11434`. The Compose file declares a bridge network named `apicopilot-net`.

Three backend services define HTTP health checks against their respective `/health` endpoints. The RAG service waits for ingestion to become healthy; the orchestrator waits for the RAG and ingestion services to start. The UI has no Compose health check in the current configuration.

## 2. Prerequisites

- Docker Engine with the Docker Compose plugin.
- Ollama installed on the host machine.
- The model configured by Compose, currently `gemma3:4b`, available in Ollama.
- Enough local disk and memory for the containers, model weights, and retrieval index.

Confirm Docker is available:

```bash
docker --version
docker compose version
```

Confirm Ollama is running and the configured model is present:

```bash
ollama list
ollama pull gemma3:4b
```

The RAG service also configures the embedding model `BAAI/bge-small-en-v1.5` and cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`. Their first use may require model downloads and additional disk space.

## 3. Start, inspect, and stop the stack

Run these commands from the repository root:

```bash
# Validate the merged Compose configuration before starting
docker compose config

# Build and start all services
docker compose up --build -d

# Inspect service state
docker compose ps

# Follow all service logs
docker compose logs -f

# Follow one service
docker compose logs -f orchestrator-service

# Stop containers and the default network
docker compose down
```

To rebuild one service after changing its Dockerfile or dependencies:

```bash
docker compose up --build -d rag-service
```

Open the UI at `http://localhost:3000`. The backend service ports are published on the host at 8000–8002 by the current Compose file.

## 4. Data and persistence

- The ingestion service mounts `./dataset` at `/dataset:ro`; the container receives a read-only view of the repository dataset.
- The RAG service stores its application data in the named Docker volume `rag_data`, mounted at `/app/data`.
- The orchestrator mounts the repository workspace at `/workspace` and also mounts host paths `/mnt/c` and `/mnt/d` into the container.

The named `rag_data` volume is separate from the source tree. Do not run `docker compose down -v` unless you deliberately intend to delete named-volume data. Back up any retrieval data that must survive machine replacement or volume loss.

## 5. Health checks and troubleshooting

Start with:

```bash
docker compose ps
docker compose logs --tail=200 ingestion-service
docker compose logs --tail=200 rag-service
docker compose logs --tail=200 orchestrator-service
docker compose logs --tail=200 ui-service
```

Useful checks from the host:

```bash
curl -f http://localhost:8000/health
curl -f http://localhost:8001/health
curl -f http://localhost:8002/health
```

Common symptoms:

| Symptom | Checks |
| --- | --- |
| Orchestrator cannot reach the model | Confirm Ollama is running on the host, `gemma3:4b` is installed, and `OLLAMA_URL` resolves to `http://host.docker.internal:11434` from the container. |
| RAG service remains unhealthy | Inspect ingestion health and logs first; the RAG service depends on ingestion health. Then inspect model-download and vector-store errors in RAG logs. |
| Ingestion service is unhealthy | Confirm the dataset directory exists and is readable, then inspect the ingestion service logs and its `/health` endpoint. |
| UI cannot call the API | Confirm the orchestrator is healthy and that the browser can reach the URL configured by `NEXT_PUBLIC_API_URL`. The current Compose value is `http://localhost:8000`. |
| Retrieval data disappears | Check that the `rag_data` named volume is still present and that the stack was not removed with `docker compose down -v`. |

## 6. Security considerations before sharing or deployment

The root Compose file is a development-oriented configuration, not a hardened public deployment. In particular:

1. **Published ports:** Compose publishes ports 3000–8002 without an explicit loopback-only host binding. Docker may expose these ports on host interfaces. Run this stack only on a trusted machine/network unless access controls and firewall rules are configured.
2. **Workspace access:** The orchestrator receives a read/write bind mount of the repository at `/workspace`, plus host directory mounts for `/mnt/c` and `/mnt/d`. This grants the container broad access to host files. Remove or narrow these mounts for deployments that do not need host-workspace editing.
3. **Ollama endpoint:** The orchestrator connects to the host Ollama service. Do not expose the Ollama endpoint to untrusted networks; restrict it to the local host or a protected private network.
4. **No authentication layer is declared in this Compose file:** Do not assume the published service endpoints are protected by authentication simply because they run in containers. Add an authenticated reverse proxy or equivalent access-control layer before making the application reachable by other users.
5. **Secrets:** Keep credentials and local configuration in untracked environment files or a secrets manager. Never commit API keys, tokens, passwords, private datasets, or personal data. Review `git diff --cached` before committing.
6. **Production configuration:** Use a dedicated production Compose/ deployment configuration with least-privilege mounts, restricted network exposure, TLS termination, authentication, resource limits, persistent-volume backup/restore procedures, and monitored health checks.

A local development stack should be treated as trusted only while it remains on a machine and network you control.

## 7. Pre-share checklist

- [ ] `docker compose config` completes successfully.
- [ ] All four containers start and the three backend health checks pass.
- [ ] Ollama is available and the configured model can be invoked.
- [ ] The UI can reach the orchestrator API.
- [ ] Retrieval data is stored in the expected `rag_data` volume.
- [ ] No secrets, private datasets, or personal information are included in the change.
- [ ] Ports and host bind mounts have been reviewed before exposing the stack beyond localhost.
- [ ] A backup and restore path exists for any data that must persist.

## 8. Reporting an operational issue

When opening an issue, include the operating system, Docker and Compose versions, the command that failed, the affected service, relevant redacted logs, and whether the failure reproduces after a clean rebuild. Remove tokens, credentials, private paths, and personal data from logs before posting.
