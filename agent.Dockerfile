# syntax=docker/dockerfile:1
# RAG agent image (Lab 6). The churn API keeps its own image: ./Dockerfile
FROM python:3.12-slim-trixie@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --system --uid 10001 --create-home app
WORKDIR /app
COPY requirements.txt requirements-agent.txt ./
RUN pip install -r requirements-agent.txt
COPY src/ ./src/
COPY kb/ ./kb/
USER app
EXPOSE 8080
CMD ["uvicorn", "src.agent.main:app", "--host", "0.0.0.0", "--port", "8080"]
