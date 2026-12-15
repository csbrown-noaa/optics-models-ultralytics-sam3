# NOAA NMFS Optics SAM 3 Model (`optics-sam3`)

This repository packages **Ultralytics SAM 3** (Segment Anything Model 3) for deployment in the NOAA NMFS Optics Strategic Initiative (OSI) Airflow / Google Cloud Batch ecosystem. It also serves as an exemplar implementation of the standardized, Vertex AI–aligned `{instances, parameters}` inference contract.

## Architecture Overview

The container maintains a strict, one-way separation of concerns (`inference_runner.py` → `app.py` → `model.py`) so the Vertex AI serving stack stays completely decoupled from Airflow / Cloud Batch plumbing:

```text
inference_runner.py  (Thin Airflow / Cloud Batch bridge)
        │
        ▼
     app.py          (Standalone Vertex AI serving + contract validation + GCS/local staging)
        │
        ▼
    model.py         (Pure-local scientific inference engine & CLI)
```

* **`model.py` (Pure-Local Inference Engine & CLI):** 100% cloud- and HTTP-agnostic. Runs static image segmentation (`mode: "predict"`) and streaming video tracking (`mode: "track"`) across Ultralytics' `SAM3SemanticPredictor`, `SAM3VideoSemanticPredictor`, `SAM3VideoPredictor`, and `SAM` classes. Exposes a lightweight `validate_inputs(instances, config)` pre-flight hook backed by optional sibling JSON schemas (`model_instances_schema.json`, `model_config_schema.json`), and writes all-or-nothing **KWCOCO JSON** output with strict MSCOCO-style RLE (or polygon) masks.
* **`app.py` (Standalone Vertex AI Serving Layer & Execution Engine):** Validates payloads against `contract_schema.json` (Draft-07), invokes `model.validate_inputs()` before touching GCS, handles shape-agnostic GCS/local staging (downloading `gs://` URIs in parallel or passing local / GCS FUSE paths straight through), serializes GPU inference behind a lock so `GET /isalive` stays responsive under Waitress, and exposes `GET /isalive` and `POST /predict`. Together, `app.py` + `model.py` can be deployed to Vertex AI without `inference_runner.py`.
* **`inference_runner.py` (Thin Airflow / Cloud Batch Bridge):** Reads the single-batch payload path from `--payload` or the `INPUT_FILE` environment variable, loads the JSON from GCS or local/FUSE disk, calls `app.execute_payload()` directly in-process (bypassing HTTP overhead and socket timeouts), writes `run_summary.json` into `parameters.output_path`, and exits `0` or `1` for Cloud Batch status reporting.

### Canonical Input Contract

All execution modes (CLI `--payload`, Vertex AI HTTP `/predict`, and Cloud Batch `inference_runner.py`) accept the exact same sparse schema (`contract_schema.json`):

```json
{
  "instances": [
    "gs://ggn-nmfs-osi-dev-1-data/<YOUR_FOLDER>/test-images/littleFish.jpg",
    "gs://ggn-nmfs-osi-dev-1-data/<YOUR_FOLDER>/test-images/snapperFish.jpg"
  ],
  "parameters": {
    "output_path": "gs://ggn-nmfs-osi-dev-1-data/<YOUR_FOLDER>/test-outputs/sam3_images/",
    "config": {
      "mode": "predict",
      "text": ["fish", "coral"],
      "conf": 0.15,
      "mask_format": "rle"
    }
  }
}
```

---

## 🧪 Staged Testing & Deployment Guide

We recommend developing and validating on a **Google Cloud Workstation with an attached GPU** (which already has `docker`, `gcloud`, and NVIDIA runtime utilities configured), progressing through three stages:

1. **Stage 1:** Pure-local CLI via `model.py` (fast inner loop, no Docker/GCS).
2. **Stage 2:** Dockerized HTTP endpoint via `app.py` (validates container, weights, GCS staging, and Vertex AI `/predict`).
3. **Stage 3:** Cloud Batch / Airflow execution via `inference_runner.py` (local container smoke test, Artifact Registry push, and Airflow DAG trigger).

### Prerequisite: Clone the Repository & Authenticate with Google Cloud

```bash
git clone https://github.com/csbrown-noaa/optics-models-ultralytics-sam3.git
cd optics-models-ultralytics-sam3
```

Ensure Application Default Credentials (ADC) are available in your local environment so container runs can access your GCS test buckets (and ensure your build host has GCS read access to pull the `sam3.pt` checkpoint):

```bash
gcloud auth application-default login
```

---

## 💻 Stage 1: Local Testing via `model.py` (No Docker, No GCS)

Because `model.py` has zero GCS or HTTP dependencies, test your SAM 3 prompts, thresholds, and KWCOCO outputs directly against local media on your workstation first.

### 1.1 Set Up a Python Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1.2 Download SAM 3 Weights Locally

Inside Docker, weights are baked into `/workspace/weights/sam3.pt`. For local workstation testing (where `/workspace` is typically not writable), download the checkpoint into a local directory and point `SAM3_MODEL_PATH` at it (or pass `model=./weights/sam3.pt` on the CLI):

```bash
mkdir -p ./weights
gcloud storage cp gs://ggn-nmfs-osi-dev-1-data/sefsc/gfisher/models/sam3/sam3.pt ./weights/sam3.pt
export SAM3_MODEL_PATH="$(pwd)/weights/sam3.pt"
```

### 1.3 Run `model.py` Against Local Sample Media

```bash
# Test 1: Static images (CLI flags + config YAML + Ultralytics-style key=value overrides)
python model.py \
  --instances ./test_payloads/images/ \
  --output-path ./local_outputs/images \
  --config ./sam3_config.yaml \
  conf=0.15 text=fish

# Test 2: Video tracking (use a higher conf to avoid VRAM OOM on dense frames)
python model.py \
  --instances ./test_payloads/videos/ \
  --output-path ./local_outputs/videos \
  mode=track text=fish conf=0.35 vid_stride=2
```

*(You can also run `model.py` directly from a local JSON payload matching the canonical contract via `python model.py --payload <path/to/local_payload.json>`.)*

---

## 🐳 Stage 2: Dockerized Testing via `app.py` (`/predict` Endpoint)

Once `model.py` behaves as expected locally, build the container and verify the standalone Vertex AI serving layer (`app.py`) against GCS test data.

### 2.1 Build the Docker Container
The `Dockerfile` downloads `sam3.pt` from GCS at build time using the build environment's GCP credentials (defaulting to `gs://ggn-nmfs-osi-dev-1-data/sefsc/gfisher/models/sam3/sam3.pt`):

```bash
docker build -t optics-sam3:latest .
```

To override the weights URI at build time:

```bash
docker build \
  --build-arg SAM3_WEIGHTS_GCS_URI=gs://ggn-nmfs-osi-dev-1-data/sefsc/gfisher/models/sam3/sam3.pt \
  -t optics-sam3:latest .
```

### 2.2 Stage Test Media & Payloads in GCS
1. Open the sample payloads in `test_payloads/` (`test_payload_images.json` and `test_payload_video.json`) and replace `<TODO_YOUR_FOLDER>` with a folder you control.
2. Upload your sample media and test payload JSONs to that GCS location (e.g., `gs://ggn-nmfs-osi-dev-1-data/<YOUR_FOLDER>/`).

### 2.3 Run the Container & Send `/predict` Requests
Start the Waitress HTTP server (`app.py` is the default `CMD`):

```bash
docker run --rm --runtime=nvidia -p 8080:8080 \
  --user "$(id -u):$(id -g)" \
  -v ~/.config/gcloud:/tmp/.config/gcloud:ro \
  -e GOOGLE_APPLICATION_CREDENTIALS=/tmp/.config/gcloud/application_default_credentials.json \
  -e GOOGLE_CLOUD_PROJECT=ggn-nmfs-osi-dev-1 \
  -e HOME=/tmp \
  -e YOLO_CONFIG_DIR=/tmp/ultralytics \
  -e TORCH_HOME=/tmp/torch \
  optics-sam3:latest
```

> **Note on local `docker run` flags:** The `-v ~/.config/gcloud:...:ro` mount is read-only and never baked into the image. Because your local ADC file is `0600` owned by your host user (while the image defaults to non-root `USER 8080`), `--user "$(id -u):$(id -g)"` lets the container read your ADC file without loosening host file permissions, and pointing `HOME` / `YOLO_CONFIG_DIR` / `TORCH_HOME` to `/tmp` keeps caches writable. None of these flags are needed in Cloud Batch or Vertex AI, where the job's attached Service Account handles GCS auth automatically as `USER 8080`.

In a second terminal, verify liveness and submit test payloads:

```bash
# Liveness check
curl -i http://localhost:8080/isalive

# Test 1: Static Images
curl -X POST http://localhost:8080/predict \
     -H "Content-Type: application/json" \
     -d @test_payloads/test_payload_images.json

# Test 2: Video Tracking
curl -X POST http://localhost:8080/predict \
     -H "Content-Type: application/json" \
     -d @test_payloads/test_payload_video.json
```

If successful, `/predict` returns HTTP 200 with `{"predictions": [{"status": "success", ...}]}`, and the KWCOCO output file appears under your GCS `output_path`.

---

## ☁️ Stage 3: Airflow / Cloud Batch Testing via `inference_runner.py`

### 3.1 Local Container Smoke Test (Exact Cloud Batch Entrypoint)
Before pushing to the registry, verify the direct-execution Airflow bridge inside Docker on your workstation (no HTTP server spawned):

```bash
docker run --rm --runtime=nvidia \
  --user "$(id -u):$(id -g)" \
  -v ~/.config/gcloud:/tmp/.config/gcloud:ro \
  -e GOOGLE_APPLICATION_CREDENTIALS=/tmp/.config/gcloud/application_default_credentials.json \
  -e GOOGLE_CLOUD_PROJECT=ggn-nmfs-osi-dev-1 \
  -e HOME=/tmp \
  -e YOLO_CONFIG_DIR=/tmp/ultralytics \
  -e TORCH_HOME=/tmp/torch \
  -e INPUT_FILE=gs://ggn-nmfs-osi-dev-1-data/<YOUR_FOLDER>/test_payload_images.json \
  optics-sam3:latest \
  python /workspace/inference_runner.py
```

*(On success, both `results.kwcoco.json` and `run_summary.json` are written under `parameters.output_path`.)*

### 3.2 Deploy to Google Artifact Registry

***!!!!NB!!!!*** The Artifact Registry is shared across all Optics SI models. Always push an **immutable version tag** (e.g., `v1.0`) alongside `:latest`, and double-check the image name so you do not overwrite another team's model.

```bash
# 1. Authenticate gcloud for registry push
gcloud auth login

# 2. Verify existing packages
gcloud artifacts packages list \
  --project=ggn-nmfs-osi-dev-1 \
  --location=us-central1 \
  --repository=nmfs-dev-uc1-docker-repository

# 3. Tag and push
REPO="us-central1-docker.pkg.dev/ggn-nmfs-osi-dev-1/nmfs-dev-uc1-docker-repository"
docker tag optics-sam3:latest ${REPO}/optics-sam3:v1.0
docker tag optics-sam3:latest ${REPO}/optics-sam3:latest

docker push ${REPO}/optics-sam3:v1.0
docker push ${REPO}/optics-sam3:latest
```

### 3.3 Register the Model in Airflow
Download `gs://ggn-nmfs-osi-dev-1-data/configs/model_runtime_definitions.json`, add the GPU-backed `optics-sam3` entry below, and upload it back to GCS:

```json
    "optics-sam3": {
        "region": "us-central1",
        "image": "us-central1-docker.pkg.dev/ggn-nmfs-osi-dev-1/nmfs-dev-uc1-docker-repository/optics-sam3:latest",
        "cpu": 4,
        "memory": "16Gi",
        "gpu": 1,
        "gpu_type": "nvidia-l4",
        "machine_type": "g2-standard-4",
        "timeout": 360000,
        "command": ["python"],
        "args": ["/workspace/inference_runner.py"]
    }
```

### 3.4 Trigger the Airflow DAG
1. Confirm your `{instances, parameters}` JSON payload is uploaded to GCS (e.g., `gs://ggn-nmfs-osi-dev-1-data/<YOUR_FOLDER>/test_payload_images.json`).
2. In the Google Cloud Console, search for **Managed Airflow** → `composer-env1` → **Open Airflow UI**.
3. Locate `nmfs-optics-pipeline-longrunning-dag` and click **Trigger DAG w/ config**.
4. Set `model_type` to `optics-sam3`.
5. Set `input_file` to the GCS URI of your uploaded JSON payload.
6. Click **Trigger** and monitor progress in the Airflow UI and under **Google Cloud Console → Batch → Logs**.

---

## ⚙️ SAM 3 `parameters.config` Reference

`parameters.config` is validated pre-flight against `model_config_schema.json` (and `instances` against `model_instances_schema.json`) before GCS media is downloaded or PyTorch is loaded. Unrecognized keys fail fast with a `ValueError`.

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `schema_version` | `string` | `"1.0"` | Optional config schema version recorded in KWCOCO metadata. |
| `mode` | `"predict" \| "track" \| null` | Auto-inferred | `"predict"` for static images; `"track"` for streaming video tracking. |
| `text` | `string \| string[] \| null` | `null` | Concept prompts (e.g., `["fish", "coral"]` or `"fish,coral"`). Routes to `SAM3SemanticPredictor` / `SAM3VideoSemanticPredictor`. |
| `bboxes`, `points`, `labels`, `multimask_output` | `array / int / bool / null` | `null` | Optional geometric prompts (interactive `SAM` / `SAM3VideoPredictor` or visual exemplars). |
| `conf` | `float` | `0.15` (`predict`) / `0.05` (`track`) | Confidence threshold (`0.0`–`1.0`). |
| `score_threshold_detection` | `float \| null` | Same as `conf` | Upstream detection threshold for `SAM3VideoSemanticPredictor` (`0.0`–`1.0`). |
| `iou` | `float` | `0.70` | IoU threshold for NMS / tracking (`0.0`–`1.0`). |
| `imgsz` | `int` | `1024` | Inference image resolution (`>= 1`). |
| `vid_stride` | `int` | `1` | Video frame stride (`track` mode only; `>= 1`, e.g., `2` = every other frame). |
| `quantize` | `8 \| 16 \| 32 \| null` | `16` | Quantization precision (`16` = FP16, `8` = INT8, `32`/`null` = FP32). |
| `retina_masks` | `bool` | `false` | Compute mask boundaries at native image resolution. |
| `mask_format` | `"rle" \| "polygon" \| "none"` | `"rle"` | Mask encoding in KWCOCO output (`"rle"` emits strict MSCOCO compressed RLE `{"size": [h, w], "counts": "..."}`). |
| `output_filename` | `string` | `"results.kwcoco.json"` | Filename written inside `parameters.output_path`. |
| `model` | `string \| null` | Resolved automatically | Override weights path. Precedence: `config.model` → `SAM3_MODEL_PATH` env var → `/workspace/weights/sam3.pt`. |
| `save` | `bool` | `false` | Whether Ultralytics writes rendered visualization images/videos (keep `false` in Cloud Batch). |
| `verbose`, `half`, `device`, `project`, `name`, `compile`, `batch`, `max_det` | Various | `null` / `false` | Optional Ultralytics engine overrides accepted by `model_config_schema.json` and forwarded when set. |

