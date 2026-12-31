FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model and the FAISS index into the image so pods start fast and offline-safe.
ENV FASTEMBED_CACHE_PATH=/opt/fastembed KB_INDEX_DIR=/opt/kb_index
COPY app ./app
COPY scripts ./scripts
COPY KBDocs ./KBDocs
RUN KB_DOCS_DIR=/build/KBDocs python -m scripts.build_index

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" PYTHONPATH=/srv \
    FASTEMBED_CACHE_PATH=/opt/fastembed KB_INDEX_DIR=/opt/kb_index \
    KB_DOCS_DIR=/srv/KBDocs PROMPT_FILE=/srv/prompts/system_prompt.md SKILL_FILE=/srv/skills/SKILL.md \
    CREWAI_DISABLE_TELEMETRY=true CREWAI_STORAGE_DIR=/tmp/crewai HOME=/tmp
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser
WORKDIR /srv
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/fastembed /opt/fastembed
COPY --from=builder /opt/kb_index /opt/kb_index
COPY app ./app
COPY prompts ./prompts
COPY skills ./skills
COPY KBDocs ./KBDocs
USER 10001
# Writable scratch dir (EKS runs with a read-only root FS); the code is found via PYTHONPATH.
WORKDIR /tmp
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
