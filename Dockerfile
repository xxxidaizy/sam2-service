FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SAM2_CHECKPOINT=/app/weights/sam2.1_hiera_tiny.pt \
    SAM2_MODEL_CFG=/app/weights/sam2.1_hiera_t.yaml \
    SAM2_DEVICE=auto

RUN apt-get update && \
    apt-get install -y --no-install-recommends git curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --no-build-isolation -r requirements.txt

COPY app ./app
COPY weights/*.yaml ./weights/

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
