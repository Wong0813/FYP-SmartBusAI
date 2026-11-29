FROM python:3.11-slim

WORKDIR /app

# Create non-root user (Hugging Face Spaces runs as uid 1000)
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    ENABLE_NEURAL_EMBEDDINGS=true \
    ENABLE_SELF_LEARNING=false

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

RUN mkdir -p /home/user/.cache/huggingface && chown -R user:user /home/user/.cache

USER user

EXPOSE 8080

CMD exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 4 --timeout 120 api.app:app
