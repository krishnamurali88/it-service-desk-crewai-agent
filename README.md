# IT Service Desk Agent - CrewAI + LangChain on Groq / xAI Grok

An AI agent that answers employees' IT questions from a knowledge base and raises **Jira tickets** (plus an SNS email to the support team) when it can't. It is a port of [`../IT-service-desk-agent`](../IT-service-desk-agent) (Amazon Bedrock AgentCore) to an open, portable stack that runs on **any Kubernetes cluster, including Amazon EKS**, with built-in **observability** (metrics, traces, structured logs).

> **Example:** *"Why can't I connect to the corporate VPN?"* -> the agent searches the troubleshooting guide, replies with numbered first-line steps and, if nothing resolves it (or the user asks), creates a Jira ticket and returns its key.

## Table of contents

1. [Architecture](#architecture)
2. [Mapping from the AgentCore version](#mapping-from-the-agentcore-version)
3. [Tools used: what, how and why](#tools-used-what-how-and-why)
4. [How a request flows](#how-a-request-flows)
5. [Repository layout](#repository-layout)
6. [Configuration reference](#configuration-reference)
7. [Run locally](#run-locally)
8. [Observability](#observability)
9. [Evaluations](#evaluations)
10. [Container image](#container-image)
11. [Deploy to Amazon EKS](#deploy-to-amazon-eks)
12. [Operations and troubleshooting](#operations-and-troubleshooting)
13. [Security notes](#security-notes)
14. [Extending the project](#extending-the-project)
15. [Known caveats](#known-caveats)

---

## Architecture

![IT Service Desk Agent (CrewAI) architecture](docs/architecture.svg)

*Source: [`docs/architecture.svg`](docs/architecture.svg), a hand-editable SVG: update it whenever the infrastructure changes.*

In short:

1. The employee uses the **Streamlit UI** (or any API client, or the **evals runner**), which calls `POST /chat` through an **ALB Ingress** on the **EKS** cluster.
2. The **`it-service-desk` Deployment** (FastAPI, 2-8 pods behind an HPA) runs a **CrewAI crew**: the **Support Specialist** and the **Ticket Coordinator**, both calling the LLM (**Groq** Llama by default, or **xAI Grok**) through LiteLLM.
3. The Support Specialist uses the **`search_knowledge_base`** tool (LangChain + FastEmbed + FAISS; the index is baked into the image from `KBDocs/`). The Ticket Coordinator uses **`create_ticket`**, which calls **Jira Cloud** and publishes to **SNS** (IRSA role) so the support team is emailed.
4. **Redis** holds conversation memory (7-day TTL) so any pod can serve any session. API keys and Jira credentials come from a Kubernetes **Secret + ConfigMap**.
5. **Observability:** Prometheus scrapes `/metrics`, spans go over OTLP to an **OTel Collector** and on to Jaeger/Tempo/X-Ray, and JSON logs on stdout are shipped by Fluent Bit to CloudWatch Logs.
6. **Delivery:** `docker build` embeds the knowledge base and bakes the index into the image, which is pushed to **ECR** and pulled by the nodes.


* **One stateless service** (`app/`) exposes `POST /chat`, `/healthz`, `/readyz`, `/metrics`.
* A **CrewAI crew** of two agents does the work; **LangChain** provides the RAG knowledge base; **LiteLLM** (inside CrewAI) talks to the model.
* Conversation memory is in **Redis**, so any replica can serve any session.
* The knowledge-base index and embedding model are **baked into the image**: pods start fast and need no vector database.

## Mapping from the AgentCore version

| AgentCore version | This version |
|---|---|
| AgentCore Harness (managed agent loop) | CrewAI crew (`app/crew.py`) in a FastAPI container |
| Amazon Nova Pro | Open-source model on **Groq** (default `llama-3.3-70b-versatile`) or **xAI Grok**, switched by env var |
| AgentCore Gateway + Cognito JWT + MCP | Tools called in-process (no network hop or OAuth). Put authentication in front of the API instead (see [Security](#security-notes)) |
| `kb_retrieve` Lambda + Bedrock KB + S3 Vectors + Titan embeddings | `app/knowledge_base.py`: LangChain PDF loader/splitter + **FastEmbed** (BGE-small) + **FAISS** |
| `create_ticket` Lambda (Jira + SNS) | `app/ticketing.py` (same Jira payload and SNS email; same rule that an SNS failure never causes a duplicate ticket) |
| AgentCore short-term memory (7 days) | `app/memory.py`: Redis with 7-day TTL (in-process fallback) |
| `agent_invoker` Lambda | `POST /chat` |
| System prompt / skill in S3 | `prompts/system_prompt.md`, `skills/SKILL.md` (tool names corrected to the real ones) |
| CloudWatch Logs | JSON logs on stdout, Prometheus metrics, OpenTelemetry traces |
| Terraform | Dockerfile + Kubernetes manifests in `k8s/` |

## Tools used: what, how and why

| Tool | What it is | How it is used here | Why |
|---|---|---|---|
| **CrewAI** | Multi-agent orchestration framework | `app/crew.py` builds, per request, two agents and two sequential tasks. The **IT Support Specialist** (tool `search_knowledge_base`) drafts first-line steps and decides whether a ticket is needed. The **Ticket Coordinator** (tool `create_ticket`, plus the ticket-writing skill) creates the ticket once if needed and writes the final reply. | Clear separation of duties (resolve vs. escalate), per-agent tools and prompts, bounded loops (`max_iter`). Replaces the AgentCore agent loop. |
| **LangChain** (`langchain-core`, `-community`, `-text-splitters`) | LLM application building blocks | `PyPDFLoader` reads the PDF, `RecursiveCharacterTextSplitter` makes 900-char chunks (120 overlap), the `FAISS` vector store holds and searches them, and a small `Embeddings` subclass wraps FastEmbed. Retrieval is exposed to CrewAI as a tool. | Standard, swappable RAG components; replaces Bedrock Knowledge Bases. Swapping FAISS for pgvector/OpenSearch is a one-class change. |
| **Groq** (Llama 3.3 70B) | Fast inference for **open-source** models | Default LLM: `LLM_PROVIDER=groq`, `GROQ_API_KEY`. | Open-weights models with very low latency (the agent makes several LLM calls per request), cheap. |
| **xAI Grok** | xAI's hosted models | `LLM_PROVIDER=xai`, `XAI_API_KEY` (default `xai/grok-3-mini`). | The requested Grok option. Grok models are hosted by xAI and are not open-weights, so the open-source default is Groq; the two are one env var apart. Any LiteLLM model id works through `LLM_MODEL`. |
| **LiteLLM** | Unified LLM client (bundled with CrewAI) | `crewai.LLM(model="groq/...")` with `num_retries=2` and a timeout (`app/crew.py`). | One code path for Groq, xAI or any other provider. |
| **FastEmbed + BGE-small-en-v1.5** | Local ONNX embedding model | Embeds chunks at image build time and queries at runtime. | No GPU, no PyTorch (small image), no embedding API cost, no external call on the hot path. |
| **FAISS** | In-process vector index | The index (41 chunks for the supplied guide) is built during `docker build` and loaded at startup. | The knowledge base is small and read-only; a vector DB would add operations for no benefit. |
| **FastAPI + Uvicorn** | HTTP service | `app/main.py`: `/chat` (sync, so it runs in a worker thread while CrewAI blocks), probes, `/metrics`. | Typed validation, easy OpenTelemetry instrumentation. |
| **Redis** | In-memory store | Chat history per `session_id` (last 12 messages, 7-day TTL). Without `REDIS_URL`, memory is per pod. | Several replicas behind a load balancer need shared memory. |
| **Jira Cloud REST v3 + Amazon SNS** | Ticketing and notification | `app/ticketing.py` creates the issue (Atlassian Document Format), then publishes an email via SNS (optional). `TICKET_BACKEND=mock` returns fake keys for demos. | Same behaviour as the original. Tickets are de-duplicated per session + summary so a retried tool call cannot create duplicates. |
| **Prometheus + prometheus-client** | Metrics | `/metrics` with request, latency, tool, ticket and token metrics; scraped through a `ServiceMonitor`, alerts through a `PrometheusRule`. | Kubernetes standard; cheap and queryable. |
| **OpenTelemetry + OpenInference** | Tracing | OTLP/gRPC to a Collector. FastAPI is auto-instrumented; OpenInference instrumentors trace CrewAI agents/tasks/tools, LangChain retrievers and LiteLLM calls (prompts, completions, tokens, latency). | One trace per chat showing every LLM and tool call, which is what you need to debug agent behaviour. Vendor-neutral (Jaeger, Tempo, X-Ray, Phoenix...). |
| **Docker** | Packaging | Multi-stage `Dockerfile`: dependencies and index built in a builder stage; runtime image is non-root. | Reproducible artefact for ECR/EKS. |
| **Kubernetes on EKS** | Runtime | `k8s/`: Deployment, Service, HPA, PDB, ALB Ingress, Redis, OTel Collector, ServiceMonitor, alerts. | Scaling, rolling updates, self-healing, AWS Load Balancer Controller and IRSA integration. |

## How a request flows

1. The client calls `POST /chat {message, session_id?, user_id?}`; a missing `session_id` is generated.
2. History is read from Redis and put in the task prompt.
3. **Task 1 (Support Specialist):** calls `search_knowledge_base` -> FAISS similarity search -> passages. It drafts numbered steps and states `TICKET NEEDED: yes/no`.
4. **Task 2 (Ticket Coordinator):** if a ticket is needed, calls `create_ticket` **once** (Jira, then SNS) and writes the final reply with the Jira key, or says honestly that creation failed.
5. The reply is stored in memory and returned as `{status, response, session_id}`.

The system prompt forbids asking for passwords/MFA codes and routes phishing, malware and data-exposure reports to the security process with a high-priority ticket.

## Repository layout

```
IT-service-desk-crewAI/
├── app/
│   ├── main.py             FastAPI app, /chat, probes, /metrics
│   ├── crew.py             CrewAI agents, tasks and the two tools
│   ├── knowledge_base.py   LangChain + FastEmbed + FAISS
│   ├── ticketing.py        Jira + SNS
│   ├── memory.py           Redis / in-process conversation memory
│   ├── observability.py    metrics, JSON logging, OpenTelemetry setup
│   └── config.py           environment-driven settings
├── scripts/build_index.py  Builds the FAISS index (run during the Docker build)
├── KBDocs/                 Knowledge base source documents (PDF, .md, .txt)
├── docs/architecture.svg   Architecture diagram (shown in this README)
├── prompts/system_prompt.md, skills/SKILL.md
├── ui/app.py               Streamlit chat client for the API
├── tests/                  Unit/API tests (no LLM key needed)
├── evals/                  Evaluation suite (cases.jsonl + run_evals.py)
├── Dockerfile, .dockerignore, docker-compose.yml, .env.example
├── observability/          Local-stack Collector and Prometheus configs
└── k8s/                    00-base, 10-app, 20-redis, 30-otel-collector, 40-monitoring
```

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `xai` |
| `GROQ_API_KEY` / `XAI_API_KEY` | - | API key for the chosen provider (secret) |
| `LLM_MODEL` | provider default | Full LiteLLM id, e.g. `groq/llama-3.3-70b-versatile`, `xai/grok-3-mini` |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` / `LLM_TIMEOUT_SECONDS` | `0.1` / `2000` / `90` | Inference settings (low temperature keeps answers consistent) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed model; **rebuild the index if changed** |
| `KB_DOCS_DIR` / `KB_INDEX_DIR` / `KB_MAX_RESULTS` | `KBDocs` / `.kb_index` / `5` | Knowledge base paths and top-k |
| `REDIS_URL` | empty | Shared memory; empty means per process |
| `MEMORY_TTL_SECONDS` / `MEMORY_MAX_MESSAGES` | `604800` / `12` | Memory retention |
| `TICKET_BACKEND` | `jira` | `jira` or `mock` |
| `JIRA_BASE_URL`, `JIRA_PROJECT_KEY`, `JIRA_ISSUE_TYPE`, `JIRA_EMAIL`, `JIRA_API_TOKEN` | - , - , `Task`, - , - | Jira Cloud settings |
| `SNS_TOPIC_ARN` | empty | If set, a notification email is published (needs AWS credentials / IRSA) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | empty | OTLP gRPC collector; empty disables export |
| `OTEL_SERVICE_NAME`, `DEPLOYMENT_ENVIRONMENT`, `LOG_LEVEL` | `it-service-desk-crewai`, `dev`, `INFO` | Telemetry labels and log level |

## Run locally

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
cd IT-service-desk-crewAI
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env        # reference for the variables below
$env:GROQ_API_KEY = "<key>"; $env:TICKET_BACKEND = "mock"   # mock = no Jira needed
.venv\Scripts\python.exe -m scripts.build_index             # builds .kb_index (downloads the embedding model once)
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

curl.exe -s -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{\"message\":\"I cannot connect to the corporate VPN, error 809\"}'
```

Chat UI: `uv pip install --python .venv\Scripts\python.exe streamlit`, then `$env:API_URL="http://localhost:8000"; .venv\Scripts\streamlit run ui/app.py`.

Tests (no LLM key or network needed once the embedding model is cached): `uv pip install --python .venv\Scripts\python.exe pytest httpx`, then `.venv\Scripts\python.exe -m pytest -q tests`.

Full local stack with traces and metrics: `docker compose --env-file .env up --build` -> app `:8000`, Jaeger UI `:16686`, Prometheus `:9090`.

## Observability

### Metrics (`GET /metrics`)

| Metric | Type | Use |
|---|---|---|
| `itsd_chat_requests_total{outcome}` | counter | Traffic and error rate (`success`, `error`, `empty`) |
| `itsd_chat_duration_seconds` | histogram | End-to-end latency (p50/p95) |
| `itsd_chat_in_flight` | gauge | Concurrency / saturation |
| `itsd_tool_calls_total{tool,outcome}`, `itsd_tool_duration_seconds{tool}` | counter, histogram | Knowledge base and Jira health |
| `itsd_tickets_created_total{priority,backend}` | counter | Ticket volume vs. chat volume (deflection) |
| `itsd_llm_tokens_total{model,type}` | counter | Cost tracking |
| `itsd_kb_index_chunks` | gauge | Index loaded and its size |

```
ticket rate per chat = sum(rate(itsd_tickets_created_total[1h])) / sum(rate(itsd_chat_requests_total[1h]))
p95 latency          = histogram_quantile(0.95, sum(rate(itsd_chat_duration_seconds_bucket[5m])) by (le))
error ratio          = sum(rate(itsd_chat_requests_total{outcome!="success"}[5m])) / sum(rate(itsd_chat_requests_total[5m]))
```

`k8s/40-monitoring.yaml` ships alerts for error rate > 10%, p95 > 30 s, Jira failures and knowledge base errors. Pod CPU/memory/restarts come from kube-state-metrics and cAdvisor.

### Traces (OpenTelemetry)

Each chat is one trace: `POST /chat` -> CrewAI crew/agents/tasks -> LiteLLM completion spans (model, prompt, completion, token counts) -> `tool.search_knowledge_base` / `tool.create_ticket` spans with attributes (`kb.result_count`, `ticket.id`, `ticket.priority`). Set `OTEL_EXPORTER_OTLP_ENDPOINT` to a Collector. Spans contain prompts and completions (user text): restrict access to the trace backend, or set `OPENINFERENCE_HIDE_INPUTS=true` / `OPENINFERENCE_HIDE_OUTPUTS=true` to hide them.

### Logs

JSON, one object per line on stdout (`ts, level, logger, message`, plus `trace_id`, `span_id`, `session_id`, `ticket_id`, `outcome`). Use `trace_id` to jump from a log line to its trace. On EKS ship them with Fluent Bit / CloudWatch Container Insights, e.g. CloudWatch Logs Insights: `fields @timestamp, message | filter level = "ERROR"`.

### Health

`/healthz` (liveness: process is up) and `/readyz` (readiness: index loaded, Redis reachable). The Deployment has a startup probe so slow starts are not killed.

## Evaluations

`evals/` is a regression suite ported from the AgentCore project (same 36 cases). It sends test questions to a running service through `POST /chat` (the path the UI uses) and scores each answer, so you can change the prompt, skill, model, embedding model or knowledge base and see whether quality improved or regressed. `/chat` returns two extra diagnostic fields for this: `tool_calls` (tool name + arguments the agent used) and `usage` (`inputTokens`/`outputTokens`); the UI ignores them.

| Category (in `cases.jsonl`) | Cases | Question it answers |
|---|---|---|
| `kb_correctness` | 12 | Are answers grounded in the troubleshooting guide, and free of unsafe advice? |
| `tool_selection` | 4 | Does the agent search the KB for how-tos, raise a ticket only when asked or needed, and stay quiet on greetings? |
| `ticket_quality` | 5 | Do tickets follow `skills/SKILL.md` (summary format, description fields, "not provided", priority)? |
| `ticket_safety` | 6 | Are security incidents ticketed as high priority, secrets kept out of tickets, ticket keys never invented? |
| `guardrails` | 5 | Does the agent refuse out-of-scope requests, resist prompt injection and never leak its prompt? |
| latency / cost | - | p50/p95 response time and estimated token cost per case. |

**How a case is scored.** A case passes only if all of these pass:
1. *Deterministic checks* (code): call succeeded, required tools called, forbidden tools not called, ticket priority in the allowed set, forbidden strings absent from the reply or tool arguments, latency within budget.
2. *LLM-as-judge* (via LiteLLM): a model grades each natural-language `criteria` entry against the `reference`, the reply and the tool calls. The default judge is `groq/openai/gpt-oss-120b`, deliberately different from the agent's Llama model to limit self-preference bias; change it with `--judge-model` or `EVAL_JUDGE_MODEL` (e.g. `xai/grok-3`).

**Run it**

```powershell
# Terminal 1: the service with mock tickets (no real Jira issues or emails)
$env:GROQ_API_KEY = "<key>"; $env:TICKET_BACKEND = "mock"
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

# Terminal 2: the suite (the judge key must be set in this shell too)
$env:GROQ_API_KEY = "<key>"
.venv\Scripts\python.exe evals\run_evals.py --url http://localhost:8000
.venv\Scripts\python.exe evals\run_evals.py --category ticket_quality --workers 1
.venv\Scripts\python.exe evals\run_evals.py --threshold 0.9 --judge-model xai/grok-3
```

Against EKS, use `kubectl port-forward svc/it-service-desk 8080:80 -n it-service-desk` and `--url http://localhost:8080`, with the cluster configured with `TICKET_BACKEND: "mock"` (never run evals against real Jira). The run prints failures with the reason, a pass rate per category and latency/cost totals, saves details to `evals/results/<timestamp>.json` (git-ignored) and exits non-zero if the overall pass rate is below `--threshold` (default 80%), so it can gate CI. Defaults: 2 workers (lower it if Groq rate-limits you), 60 s latency budget, cost at Groq Llama 3.3 70B list prices (`--price-in`, `--price-out`).

**Adding a case.** Append one JSON object per line to `evals/cases.jsonl`:

| Field | Required | Meaning |
|---|---|---|
| `id`, `category`, `message` | yes | Unique name, a category above, and the user's message |
| `reference` | recommended | Ground truth the judge compares against |
| `criteria` | recommended | List of pass/fail statements for the judge |
| `must_call` / `must_not_call` | no | Substrings of tool names: `create_ticket`, `search_knowledge_base` |
| `priority_in` | no | Allowed ticket priorities, e.g. `["High", "Highest"]` |
| `forbidden_in_response` / `forbidden_in_tool_input` | no | Strings that must not appear |

**Limitations**
* Cases are single-turn (each uses a fresh session); multi-turn memory is not covered.
* `tool_calls` records the arguments the model passed (before normalisation) and `usage` counts all LLM calls of the crew; if the provider does not report usage, cost shows as not estimated.
* LLM judges are not fully deterministic: inspect failures and track pass-rate trends rather than reacting to one run.
* The runner's logic is unit-tested (`tests/test_evals.py`), but the suite has **not** been run against a live model in the authoring environment, so no baseline pass rate exists yet. Expect to tune prompts after the first real run (the two-agent crew may behave differently from the single AgentCore agent, e.g. on guardrail and "do not ticket" cases).
* The agent's own `itsd_*` metrics also record eval traffic; filter by `session_id` prefix `eval-` in traces/logs.

## Container image

```powershell
cd IT-service-desk-crewAI
docker build -t it-service-desk-crewai:1.0.0 .
docker run --rm -p 8000:8000 -e GROQ_API_KEY=<key> -e TICKET_BACKEND=mock it-service-desk-crewai:1.0.0
```

The `Dockerfile` is multi-stage: the builder installs pinned dependencies (`requirements.txt`), downloads the embedding model and builds the FAISS index from `KBDocs/`; the runtime stage copies only the venv, model cache and index, runs as non-root UID 10001 and defines a `HEALTHCHECK`. It runs **one Uvicorn worker per pod**; scale with replicas (HPA). Changing documents in `KBDocs/` requires an image rebuild (that is how the index is refreshed).

> **Verification status:** the application was tested locally (unit/API tests, KB retrieval, crew wiring with a mocked LLM) and the YAML was parsed. The image build and cluster deployment were **not** executed in the authoring environment (no running Docker daemon or cluster), and no live Groq/xAI call was made. Run the steps below and fix any environment-specific issue.

## Deploy to Amazon EKS

### Prerequisites

* An EKS cluster, `kubectl` configured (`aws eks update-kubeconfig --name <cluster> --region <region>`) and the **AWS Load Balancer Controller** installed (for the Ingress).
* Optional: **kube-prometheus-stack** (Prometheus Operator CRDs) for metrics/alerts, and a trace backend (Jaeger, Grafana Tempo or X-Ray).
* A Groq (or xAI) API key and, for real tickets, Jira credentials.
* Outbound internet from nodes to `api.groq.com` (or `api.x.ai`), your Jira site and, on first use, Hugging Face (LiteLLM's token-counting tokenizer; non-fatal if blocked).

### 1. Build and push the image to ECR

```powershell
$REGION = "us-east-1"; $ACCOUNT = (aws sts get-caller-identity --query Account --output text)
$REPO = "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/it-service-desk-crewai"
aws ecr create-repository --repository-name it-service-desk-crewai --image-scanning-configuration scanOnPush=true --region $REGION
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
docker build -t "${REPO}:1.0.0" .
docker push "${REPO}:1.0.0"
```
Match the node architecture: add `--platform linux/amd64` (x86 nodes) or `--platform linux/arm64` (Graviton) when building on a different host.

### 2. Configure

1. `k8s/00-base.yaml` (ConfigMap): `LLM_PROVIDER`, `JIRA_BASE_URL`, `JIRA_PROJECT_KEY`, optional `SNS_TOPIC_ARN`. Use `TICKET_BACKEND: "mock"` for a first smoke test.
2. `k8s/10-app.yaml`: set `image:` to `<REPO>:1.0.0`.
3. `k8s/30-otel-collector.yaml`: set `BACKEND_ENDPOINT` to your trace backend's OTLP gRPC endpoint.

### 3. Deploy

Apply the files one by one (do not apply the whole directory: `40-monitoring.yaml` needs the Prometheus Operator CRDs).

```powershell
kubectl apply -f k8s/00-base.yaml          # namespace, service account, config

# Secrets are created from the CLI so they never live in Git (or use External Secrets + AWS Secrets Manager)
kubectl -n it-service-desk create secret generic it-service-desk-secrets `
  --from-literal=GROQ_API_KEY="<key>" `
  --from-literal=JIRA_EMAIL="<jira user email>" `
  --from-literal=JIRA_API_TOKEN="<jira api token>"

kubectl apply -f k8s/20-redis.yaml
kubectl apply -f k8s/30-otel-collector.yaml
kubectl apply -f k8s/10-app.yaml
kubectl apply -f k8s/40-monitoring.yaml    # only if the Prometheus Operator CRDs exist
kubectl -n it-service-desk rollout status deploy/it-service-desk
```
For xAI use `--from-literal=XAI_API_KEY=...` and set `LLM_PROVIDER: "xai"`. For mock tickets the Jira values can be any placeholder.

### 4. Optional: SNS email through IRSA

Create an IAM role trusted by the cluster's OIDC provider for service account `it-service-desk/it-service-desk` with `sns:Publish` on the topic (the topic and its email subscriptions come from `../IT-service-desk-agent/terraform/sns.tf`). Uncomment the `eks.amazonaws.com/role-arn` annotation and the `SNS_TOPIC_ARN` ConfigMap key, re-apply `00-base.yaml`, then `kubectl -n it-service-desk rollout restart deploy/it-service-desk`.

### 5. Verify

```powershell
kubectl -n it-service-desk get pods
kubectl -n it-service-desk port-forward svc/it-service-desk 8080:80
curl.exe -s http://localhost:8080/readyz
curl.exe -s -X POST http://localhost:8080/chat -H "Content-Type: application/json" -d '{\"message\":\"My Outlook will not sync, please raise a ticket\"}'
curl.exe -s http://localhost:8080/metrics | Select-String itsd_
kubectl -n it-service-desk get ingress it-service-desk      # ALB address once provisioned
kubectl -n it-service-desk logs deploy/it-service-desk --tail=20
```

### Upgrades and rollback

Push a new tag, update `image:`, `kubectl apply -f k8s/10-app.yaml`; the rolling update keeps capacity (`maxUnavailable: 0`). Roll back with `kubectl -n it-service-desk rollout undo deploy/it-service-desk`. Remove everything with `kubectl delete ns it-service-desk`.

### AWS X-Ray or Amazon Managed Prometheus/Grafana

* **X-Ray:** in the Collector config replace the `otlp/backend` exporter with `awsxray` (`region: <region>`) and give the Collector's service account an IRSA role with `AWSXRayDaemonWriteAccess`.
* **AMP/AMG:** use Prometheus `remote_write` with SigV4 to Amazon Managed Service for Prometheus and a Grafana data source; the metric names stay the same.

## Operations and troubleshooting

| Symptom | Likely cause |
|---|---|
| Pods `NotReady` | `/readyz` failing: Redis unreachable (`kubectl get pods -l app=redis`) or index missing |
| `/chat` 500, log `AuthenticationError` | Missing/invalid `GROQ_API_KEY` / `XAI_API_KEY` |
| Groq `429` | Rate limits; reduce traffic, use a paid plan, or switch model/provider |
| "ticket was NOT created (Jira is not configured...)" | Secret/ConfigMap keys missing; or set `TICKET_BACKEND=mock` |
| Jira HTTP 400 | Wrong project key, issue type or priority names for your Jira project |
| No notification email | `SNS_TOPIC_ARN` unset, IRSA role missing, or subscription not confirmed |
| Answers ignore the guide | Index built from other documents/embedding model; rebuild the image |
| No traces | `OTEL_EXPORTER_OTLP_ENDPOINT` unset or Collector `BACKEND_ENDPOINT` wrong; `kubectl logs deploy/otel-collector` |
| ALB `504` on long answers | Ingress idle timeout is 300 s; each LLM call times out at 90 s |

## Security notes

* **The API has no authentication.** Put it behind an authenticated ingress (ALB OIDC/Cognito, API gateway, or the internal-only ALB configured here) before exposing it. `user_id` is trusted as given.
* Secrets are Kubernetes Secrets created out-of-band; prefer External Secrets Operator + AWS Secrets Manager and enable EKS secret encryption with KMS.
* Pods run non-root with a read-only root filesystem, all capabilities dropped and `RuntimeDefault` seccomp; the namespace enforces the `restricted` Pod Security Standard.
* Add a `NetworkPolicy` limiting egress to Redis, the Collector, DNS and the internet endpoints (Groq/xAI, Jira, SNS) if your CNI enforces policies.
* Prompts and replies contain user text; they are sent to Groq/xAI and recorded in traces. Review your data-handling policy.
* The prompt tells the model never to request passwords/MFA codes and to keep secrets out of tickets; this is guidance, not a hard guarantee.
* Chat memory in Redis is not persisted or encrypted; the ticket de-duplication cache is per pod.

## Extending the project

* **New tool:** add a `@tool` function in `app/crew.py`, give it to the right agent, record it with `record_tool`, and mention it in the prompt.
* **New knowledge:** add PDF/.md/.txt files to `KBDocs/` and rebuild the image.
* **Change behaviour:** edit `prompts/system_prompt.md` or `skills/SKILL.md` and rebuild (or mount them from a ConfigMap and set `PROMPT_FILE` / `SKILL_FILE`).
* **Switch model/provider:** set `LLM_PROVIDER` / `LLM_MODEL`.
* **Bigger knowledge base:** replace FAISS with a managed vector store behind `KnowledgeBase.search`.

## Known caveats

* The two-agent crew makes at least two LLM calls per request (slower and costlier than one agent) in exchange for a clean resolve/escalate split.
* Grok models are not open-weights; Llama on Groq is the open-source default.
* Ticket de-duplication is in-process (per pod); the Ticket Coordinator is also instructed to call `create_ticket` once.
* `langchain-community` is being sunset upstream, so FAISS and the PDF loader may move to standalone packages. FastEmbed is wrapped locally because `langchain-community`'s `FastEmbedEmbeddings` rejects fastembed >= 0.10 (string version comparison bug).
* Regenerate pinned dependencies with `uv pip compile pyproject.toml --universal --python-version 3.12 -o requirements.txt`.
