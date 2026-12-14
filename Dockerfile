FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

WORKDIR /workspace

# System dependencies required by OpenCV, video decoding (ffmpeg), and Ultralytics
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
        ca-certificates \
        git && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies first to maximize Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Build-time GCS URI for SAM 3 weights (assumes build environment has GCS read access)
ARG SAM3_WEIGHTS_GCS_URI="gs://ggn-nmfs-osi-dev-1-data/sefsc/gfisher/models/sam3/sam3.pt"
ENV SAM3_MODEL_PATH="/workspace/weights/sam3.pt"

RUN mkdir -p /workspace/weights && \
    python -c "\
from google.cloud import storage; \
uri = '${SAM3_WEIGHTS_GCS_URI}'; \
bucket, blob = uri.replace('gs://', '', 1).split('/', 1); \
print(f'Downloading {uri} -> ${SAM3_MODEL_PATH}...'); \
storage.Client().bucket(bucket).blob(blob).download_to_filename('${SAM3_MODEL_PATH}')"

# Copy application code and schemas
COPY model.py .
COPY app.py .
COPY inference_runner.py .
COPY contract_schema.json .
COPY model_instances_schema.json .
COPY model_config_schema.json .

ENV HOME=/workspace
ENV PYTHONUNBUFFERED=1
# Direct Ultralytics/Torch caches to writable /workspace paths for non-root UID 8080
ENV YOLO_CONFIG_DIR=/workspace/.config/Ultralytics
ENV TORCH_HOME=/workspace/.cache/torch

# Set non-root permissions required by GCP Cloud Batch / Vertex AI
RUN mkdir -p /workspace/.config/Ultralytics /workspace/.cache/torch && \
    chown -R 8080:8080 /workspace && \
    chmod -R 777 /tmp

USER 8080
EXPOSE 8080

# Default entrypoint for Cloud Batch / Airflow execution
# CMD ["python", "inference_runner.py"]

# For Vertex AI online endpoint deployment, use app.py instead:
CMD ["python", "app.py"]
