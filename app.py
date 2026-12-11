"""
app.py - Standalone Vertex AI-Compatible Serving Layer & Execution Engine

Owns the standardized Optics sparse inference contract, GCS/local staging,
and HTTP serving endpoints:
  - GET  /isalive  -> Liveness / readiness probe (HTTP 200)
  - POST /predict  -> Accepts the sparse `{instances, parameters}` contract

Expected payload structure:
    {
        "instances": [
            "gs://..." | "/local/path",                  # mono
            ["gs://.../port.jpg", "gs://.../stbd.jpg"],  # positional multi-camera
            {"left": "gs://...", "right": "gs://..."}    # named multi-camera
        ],
        "parameters": {
            "output_path": "gs://bucket/prefix/" | "/local/or/fuse/dir",
            "config": { ...opaque model-specific config... }
        }
    }

Separation of Concerns:
  - `app.py` + `model.py` are completely standalone for Vertex AI deployments.
  - `inference_runner.py` imports `app.execute_payload()` to bridge Airflow /
    Cloud Batch directly into this execution layer without HTTP overhead.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import shutil
import signal
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from waitress import serve

import model

try:
    import jsonschema
except ImportError:  # pragma: no cover - fallback validator handles minimal envs
    jsonschema = None  # type: ignore[assignment]


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sparse Outer Contract Schema (Draft-07)
# ---------------------------------------------------------------------------

CONTRACT_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "Optics Model Inference Contract",
    "description": "Vertex AI-compatible, model-agnostic inference payload.",
    "type": "object",
    "properties": {
        "instances": {
            "type": "array",
            "minItems": 1,
            "items": {
                "oneOf": [
                    {
                        "type": "string",
                        "minLength": 1,
                    },
                    {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "string",
                            "minLength": 1,
                        },
                    },
                    {
                        "type": "object",
                        "minProperties": 1,
                        "additionalProperties": {
                            "type": "string",
                            "minLength": 1,
                        },
                    },
                ]
            },
        },
        "parameters": {
            "type": "object",
            "properties": {
                "output_path": {
                    "type": "string",
                    "minLength": 1,
                },
                "config": {
                    "type": "object",
                    "additionalProperties": True,
                },
            },
            "required": ["output_path"],
            "additionalProperties": False,
        },
    },
    "required": ["instances", "parameters"],
    "additionalProperties": False,
}

MAX_IO_WORKERS = 16
InstanceItem = Union[str, List[str], Dict[str, str]]

# 360000 seconds = 100 hours to accommodate long-running video inference requests
CHANNEL_TIMEOUT = int(os.environ.get("CHANNEL_TIMEOUT", "360000"))
PORT = int(os.environ.get("PORT", "8080"))

app = Flask(__name__)
CORS(app)


# ---------------------------------------------------------------------------
# Contract Validation Helpers
# ---------------------------------------------------------------------------

def _is_valid_instance_item(item: Any) -> bool:
    """Return True if an instance item is a non-empty file path, list of paths, or camera-to-path dict."""
    if isinstance(item, str):
        return bool(item.strip())
    if isinstance(item, list):
        return bool(item) and all(isinstance(x, str) and bool(x.strip()) for x in item)
    if isinstance(item, dict):
        return bool(item) and all(
            isinstance(k, str) and bool(k.strip()) and isinstance(v, str) and bool(v.strip())
            for k, v in item.items()
        )
    return False


def validate_payload(payload: Any) -> Dict[str, Any]:
    """
    Validate an incoming inference payload against the sparse outer contract.
    Uses `jsonschema` when available, with a strict built-in fallback.
    Raises ValueError on any contract violation.
    """
    if not isinstance(payload, dict):
        raise ValueError(f"Payload must be a JSON object, got {type(payload).__name__}.")

    if jsonschema is not None:
        try:
            jsonschema.validate(instance=payload, schema=CONTRACT_SCHEMA)
        except jsonschema.ValidationError as exc:
            path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
            raise ValueError(f"Payload contract validation failed at '{path}': {exc.message}") from exc
    else:
        allowed_root = {"instances", "parameters"}
        extra_root = set(payload.keys()) - allowed_root
        if extra_root:
            raise ValueError(f"Unexpected root field(s): {sorted(extra_root)}")

        instances = payload.get("instances")
        if not isinstance(instances, list) or not instances or not all(
            _is_valid_instance_item(x) for x in instances
        ):
            raise ValueError(
                "'instances' must be a non-empty list of file paths (str), "
                "positional camera groups (list[str]), or named camera groups (dict[str, str])."
            )

        params = payload.get("parameters")
        if not isinstance(params, dict):
            raise ValueError("'parameters' must be a JSON object.")

        allowed_params = {"output_path", "config"}
        extra_params = set(params.keys()) - allowed_params
        if extra_params:
            raise ValueError(f"Unexpected parameters field(s): {sorted(extra_params)}")

        output_path = params.get("output_path")
        if not isinstance(output_path, str) or not output_path.strip():
            raise ValueError("'parameters.output_path' must be a non-empty string.")

        if "config" in params and not isinstance(params["config"], dict):
            raise ValueError("'parameters.config' must be a JSON object.")

    return payload


# ---------------------------------------------------------------------------
# GCS & Local Staging Helpers (Lazy-Imported GCP SDK)
# ---------------------------------------------------------------------------

def is_gcs_uri(path_str: str) -> bool:
    """Return True if the given path string is a Google Cloud Storage URI."""
    return isinstance(path_str, str) and path_str.startswith("gs://")


def parse_gcs_uri(uri: str) -> Tuple[str, str]:
    """Split a `gs://bucket/path/to/object` URI into `(bucket_name, blob_path)`."""
    if not is_gcs_uri(uri):
        raise ValueError(f"Expected gs:// URI, got: {uri}")
    without_scheme = uri[len("gs://"):]
    parts = without_scheme.split("/", 1)
    bucket_name = parts[0]
    blob_path = parts[1] if len(parts) > 1 else ""
    if not bucket_name:
        raise ValueError(f"Invalid GCS URI (missing bucket name): {uri}")
    return bucket_name, blob_path


def get_gcs_client():
    """Lazily instantiate the Google Cloud Storage client only when gs:// URIs are used."""
    from google.cloud import storage

    return storage.Client()


def _download_single_gcs_file(client: Any, uri: str, dest: Path) -> Path:
    """Download one GCS object to `dest`, ensuring parent directories exist."""
    bucket_name, blob_path = parse_gcs_uri(uri)
    blob = client.bucket(bucket_name).blob(blob_path)
    if not blob.exists():
        raise FileNotFoundError(f"Input object not found in GCS: {uri}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(str(dest))
    return dest


def _iter_leaf_paths(instances: List[InstanceItem]) -> Iterator[str]:
    """Yield every leaf file path string across mono, list-grouped, or dict-grouped instances."""
    for item in instances:
        if isinstance(item, str):
            yield item
        elif isinstance(item, list):
            for sub in item:
                yield sub
        elif isinstance(item, dict):
            for sub in item.values():
                yield sub


def _replace_leaf_paths(
    instances: List[InstanceItem],
    path_map: Dict[str, str],
) -> List[InstanceItem]:
    """Return a copy of `instances` with any mapped leaf URIs replaced by local paths."""
    resolved: List[InstanceItem] = []
    for item in instances:
        if isinstance(item, str):
            resolved.append(path_map.get(item, item))
        elif isinstance(item, list):
            resolved.append([path_map.get(sub, sub) for sub in item])
        elif isinstance(item, dict):
            resolved.append({k: path_map.get(v, v) for k, v in item.items()})
    return resolved


def _stage_inputs(instances: List[InstanceItem], inputs_dir: Path, run_id: str) -> List[InstanceItem]:
    """
    Resolve `instances` into local file paths for `model.py`, preserving nested
    mono/stereo/multi-camera structure:
      - Local/FUSE paths are passed straight through untouched.
      - Unique `gs://` leaf URIs are downloaded in parallel into `inputs_dir`,
        disambiguating duplicate basenames via a deterministic URI hash subdirectory.
    """
    unique_gcs_uris = list(dict.fromkeys(p for p in _iter_leaf_paths(instances) if is_gcs_uri(p)))
    if not unique_gcs_uris:
        return _replace_leaf_paths(instances, {})

    name_counts: Dict[str, int] = {}
    for uri in unique_gcs_uris:
        _, blob_path = parse_gcs_uri(uri)
        filename = os.path.basename(blob_path)
        if not filename:
            raise ValueError(f"GCS input URI must point to a file, not a directory: {uri}")
        name_counts[filename] = name_counts.get(filename, 0) + 1

    inputs_dir.mkdir(parents=True, exist_ok=True)
    client = get_gcs_client()

    logger.info("[%s] Downloading %d GCS input file(s) to %s...", run_id, len(unique_gcs_uris), inputs_dir)

    download_tasks: List[Tuple[str, Path]] = []
    for uri in unique_gcs_uris:
        _, blob_path = parse_gcs_uri(uri)
        filename = os.path.basename(blob_path)
        if name_counts[filename] > 1:
            short_hash = hashlib.sha1(uri.encode("utf-8")).hexdigest()[:8]
            dest = inputs_dir / short_hash / filename
        else:
            dest = inputs_dir / filename
        download_tasks.append((uri, dest))

    uri_to_local: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(MAX_IO_WORKERS, len(download_tasks))) as executor:
        future_map = {
            executor.submit(_download_single_gcs_file, client, uri, dest): uri
            for uri, dest in download_tasks
        }
        for future in as_completed(future_map):
            uri = future_map[future]
            try:
                uri_to_local[uri] = str(future.result())
            except Exception as exc:
                raise RuntimeError(f"Failed to download '{uri}': {exc}") from exc

    return _replace_leaf_paths(instances, uri_to_local)


def _upload_output_directory(local_out_dir: Path, gcs_output_prefix: str, run_id: str) -> List[str]:
    """
    Upload all files written inside `local_out_dir` to `gcs_output_prefix`,
    preserving relative subdirectory structure. Returns the list of uploaded GCS URIs.
    """
    files_to_upload = sorted(p for p in local_out_dir.rglob("*") if p.is_file())
    if not files_to_upload:
        raise FileNotFoundError(
            f"model.py finished, but wrote no output files in {local_out_dir}"
        )

    bucket_name, base_prefix = parse_gcs_uri(gcs_output_prefix)
    base_prefix = base_prefix.rstrip("/")

    client = get_gcs_client()
    bucket = client.bucket(bucket_name)
    uploaded_uris: List[str] = []

    logger.info(
        "[%s] Uploading %d output artifact(s) to %s...",
        run_id,
        len(files_to_upload),
        gcs_output_prefix,
    )

    def _upload_one(file_path: Path) -> str:
        rel_posix = file_path.relative_to(local_out_dir).as_posix()
        blob_path = f"{base_prefix}/{rel_posix}" if base_prefix else rel_posix
        content_type, _ = mimetypes.guess_type(str(file_path))
        content_type = content_type or "application/octet-stream"
        blob = bucket.blob(blob_path)
        blob.upload_from_filename(str(file_path), content_type=content_type)
        return f"gs://{bucket_name}/{blob_path}"

    with ThreadPoolExecutor(max_workers=min(MAX_IO_WORKERS, len(files_to_upload))) as executor:
        futures = [executor.submit(_upload_one, fp) for fp in files_to_upload]
        for future in as_completed(futures):
            uploaded_uris.append(future.result())

    uploaded_uris.sort()
    return uploaded_uris


# ---------------------------------------------------------------------------
# Core Execution Engine (Used by /predict AND Direct Batch Runner)
# ---------------------------------------------------------------------------

def execute_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and execute a single `{instances, parameters}` payload:
      1. Validate outer sparse contract.
      2. Run optional `model.validate_config(config)` hook before downloading media.
      3. Stage any `gs://` leaf inputs locally (preserving mono/multi-cam structure).
      4. Run `model.run_inference()` locally (return value is optional / void-safe).
      5. Upload all artifacts written to `local_output_dir` if `output_path` is `gs://`.
      6. Clean up temporary staging workspace strictly in `finally`.

    Returns a lightweight, standardized JSON-serializable execution status envelope.
    """
    validated = validate_payload(payload)
    instances: List[InstanceItem] = validated["instances"]
    params: Dict[str, Any] = validated["parameters"]
    output_path: str = params["output_path"]
    config: Dict[str, Any] = dict(params.get("config") or {})

    # Optional fail-fast hook: validate model-specific config before touching GCS
    validate_cfg_hook = getattr(model, "validate_config", None)
    if callable(validate_cfg_hook):
        validate_cfg_hook(config)

    run_id = f"run_{uuid.uuid4().hex[:12]}"
    needs_gcs_in = any(is_gcs_uri(p) for p in _iter_leaf_paths(instances))
    needs_gcs_out = is_gcs_uri(output_path)

    run_dir: Optional[Path] = Path(f"/tmp/{run_id}") if (needs_gcs_in or needs_gcs_out) else None

    try:
        # 1. Stage inputs (shape-agnostic GCS downloads or zero-copy local/FUSE passthrough)
        if needs_gcs_in and run_dir is not None:
            local_instances = _stage_inputs(instances, run_dir / "inputs", run_id)
        else:
            local_instances = _replace_leaf_paths(instances, {})

        # 2. Prepare output directory (local staging for GCS upload, or direct local/FUSE path)
        if needs_gcs_out and run_dir is not None:
            local_output_dir = run_dir / "outputs"
            local_output_dir.mkdir(parents=True, exist_ok=True)
        else:
            local_output_dir = Path(output_path).expanduser().resolve()
            local_output_dir.mkdir(parents=True, exist_ok=True)

        # 3. Delegate to pure-local model.py (return value is optional)
        logger.info("[%s] Invoking model.run_inference() on %d instance(s)...", run_id, len(local_instances))
        model_result = model.run_inference(
            instances=local_instances,
            output_path=str(local_output_dir),
            config=config,
        )

        # 4. Upload all staged output artifacts back to GCS if requested
        uploaded_uris: Optional[List[str]] = None
        if needs_gcs_out:
            uploaded_uris = _upload_output_directory(local_output_dir, output_path, run_id)

        # 5. Assemble standardized status envelope, optionally merging model metadata
        summary: Dict[str, Any] = {}
        if isinstance(model_result, dict):
            summary.update(model_result)

        summary["status"] = summary.get("status", "success")
        summary["run_id"] = run_id
        summary["output_path"] = output_path if needs_gcs_out else str(local_output_dir)
        if uploaded_uris is not None:
            summary["uploaded_files"] = uploaded_uris

        logger.info("[%s] Execution completed successfully.", run_id)
        return summary

    finally:
        if run_dir is not None and run_dir.exists():
            logger.info("[%s] Cleaning up temporary staging directory %s...", run_id, run_dir)
            shutil.rmtree(run_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Vertex AI HTTP Routes & Server Lifecycle
# ---------------------------------------------------------------------------

def handle_sigterm(*_args) -> None:
    """Clean up any in-flight `/tmp/run_*` staging directories on container termination."""
    logger.info("Received SIGTERM, cleaning up temporary workspaces and shutting down...")
    try:
        for item in os.listdir("/tmp"):
            if item.startswith("run_"):
                shutil.rmtree(os.path.join("/tmp", item), ignore_errors=True)
    except Exception as exc:  # pragma: no cover
        logger.warning("Error during /tmp cleanup: %s", exc)
    os._exit(0)


@app.route("/isalive", methods=["GET"])
def is_alive() -> Response:
    """Vertex AI / Cloud Run liveness and readiness probe."""
    return Response(status=200)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Vertex AI-compatible prediction endpoint.

    Returns HTTP 200 with `{"predictions": [<summary>]}` on success,
    HTTP 400 on schema/input errors, or HTTP 500 on unexpected failures.
    """
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Missing or invalid JSON request body."}), 400

    try:
        summary = execute_payload(payload)
        return jsonify({"predictions": [summary]}), 200

    except (ValueError, FileNotFoundError) as client_err:
        logger.warning("Client/validation error in /predict: %s", client_err)
        return jsonify({"error": str(client_err)}), 400

    except Exception as exc:
        logger.exception("Unhandled error in /predict: %s", exc)
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    logger.info("Starting Waitress WSGI server on http://0.0.0.0:%d", PORT)
    logger.info("Channel timeout set to %ds", CHANNEL_TIMEOUT)

    signal.signal(signal.SIGTERM, handle_sigterm)
    serve(app, host="0.0.0.0", port=PORT, channel_timeout=CHANNEL_TIMEOUT)
