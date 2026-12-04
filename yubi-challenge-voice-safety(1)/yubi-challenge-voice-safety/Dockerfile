FROM python:3.11.4-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Makefile README.md SUBMISSION.md ./
COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8080

CMD ["python", "-m", "voice_audit.cli", "run-all"]
