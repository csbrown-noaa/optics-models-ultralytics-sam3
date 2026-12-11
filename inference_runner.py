"""
inference_runner.py - Thin Airflow / Cloud Batch Bridge

Bridges Airflow / Google Cloud Batch jobs directly into `app.execute_payload()`
without spawning a background HTTP server.

Dependency hierarchy:
    inference_runner.py (Airflow / Cloud Batch bridge)
        └── app.py (Vertex AI serving + contract validation + GCS staging)
                └── model.py (Pure-local scientific inference engine)

Responsibilities:
  1. Resolve the single-batch `{instances, parameters}` payload path from
     `--payload`, `INPUT_PAYLOAD_PATH`, or legacy `INPUT_FILE`.
  2. Load the payload JSON from GCS (`gs://...`) or local/FUSE disk.
  3. Invoke `app.execute_payload(payload)` directly in-process.
  4. Optionally write the lightweight JSON summary to `JSON_OUTPUT_LOCATION`.
  5. Exit 0 on success or 1 on failure for Cloud Batch job status reporting.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import app


logger = logging.getLogger(__name__)

# Supported payload path environment variables (new HLD first, legacy DAG fallback)
PAYLOAD_ENV_VARS = ("INPUT_PAYLOAD_PATH", "INPUT_FILE")
JSON_OUTPUT_ENV_VAR = "JSON_OUTPUT_LOCATION"


def load_json_from_path(uri_or_path: str) -> Dict[str, Any]:
    """Load a JSON object from either a GCS URI or a local/FUSE file path."""
    if app.is_gcs_uri(uri_or_path):
        logger.info("[RUNNER] Fetching JSON payload from GCS: %s", uri_or_path)
        client = app.get_gcs_client()
        bucket_name, blob_path = app.parse_gcs_uri(uri_or_path)
        blob = client.bucket(bucket_name).blob(blob_path)
        if not blob.exists():
            raise FileNotFoundError(f"Payload not found in GCS: {uri_or_path}")
        raw_text = blob.download_as_text(encoding="utf-8")
    else:
        local_path = Path(uri_or_path).expanduser().resolve()
        logger.info("[RUNNER] Reading local JSON payload: %s", local_path)
        if not local_path.exists():
            raise FileNotFoundError(f"Payload file not found: {local_path}")
        raw_text = local_path.read_text(encoding="utf-8")

    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {uri_or_path}, got {type(data).__name__}.")
    return data


def write_json_to_path(data: Dict[str, Any], uri_or_path: str) -> None:
    """Write a JSON object to either a GCS URI or a local/FUSE file path."""
    serialized = json.dumps(data, indent=2)
    if app.is_gcs_uri(uri_or_path):
        client = app.get_gcs_client()
        bucket_name, blob_path = app.parse_gcs_uri(uri_or_path)
        blob = client.bucket(bucket_name).blob(blob_path)
        blob.upload_from_string(serialized, content_type="application/json")
        logger.info("[RUNNER] Uploaded JSON summary to %s", uri_or_path)
    else:
        dest = Path(uri_or_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(serialized, encoding="utf-8")
        logger.info("[RUNNER] Wrote JSON summary to %s", dest)


def _resolve_payload_location(cli_payload: Optional[str]) -> str:
    """Resolve payload path from CLI flag, INPUT_PAYLOAD_PATH, or legacy INPUT_FILE."""
    if cli_payload:
        return cli_payload
    for env_var in PAYLOAD_ENV_VARS:
        val = os.environ.get(env_var)
        if val:
            logger.info("[RUNNER] Using payload path from env var %s=%s", env_var, val)
            return val
    raise ValueError(
        f"No payload path provided. Pass --payload or set one of: {', '.join(PAYLOAD_ENV_VARS)}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cloud Batch direct inference runner for the Optics sparse model contract."
    )
    parser.add_argument(
        "--payload",
        type=str,
        default=None,
        help="GCS URI or local path to the {instances, parameters} JSON payload.",
    )
    parser.add_argument(
        "--json-output",
        type=str,
        default=None,
        help="Optional GCS URI or local path to write the lightweight JSON execution summary.",
    )
    args = parser.parse_args(argv)

    logger.info("==================================================")
    logger.info("  Starting Optics Cloud Batch Inference Runner    ")
    logger.info("==================================================")

    try:
        payload_location = _resolve_payload_location(args.payload)
        payload = load_json_from_path(payload_location)
        summary = app.execute_payload(payload)

        json_out = args.json_output or os.environ.get(JSON_OUTPUT_ENV_VAR)
        if json_out:
            write_json_to_path(summary, json_out)

        print(json.dumps(summary, indent=2), flush=True)
        logger.info("[RUNNER] Job complete. Exiting 0.")
        return 0

    except Exception as exc:
        logger.exception("[RUNNER] Inference job failed: %s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sys.exit(main())
